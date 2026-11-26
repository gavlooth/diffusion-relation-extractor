#!/usr/bin/env bun
// H100: from the first-three run (gold likelihood on), the measured seconds per document and the
// projection of all 20 documents with the gold likelihood on; the branch it selects, fixed at
// registration: at most 9,000 s (150 GPU-minutes) runs the remaining 17 with the gold likelihood on
// (rest: LIMIT = 1.5 x the projection of those 17, HANG = 2 x the longest measured document, at least
// the 600 s deadline); above it runs the 20-document stop and count measurement with the gold
// likelihood off (count). When fewer than three documents finished inside the 2,700 s wrapper, the
// document still running counts as having taken at least the time since the last finished one, which
// gives a lower bound of the projection.
// Usage: bun experiments/tools/h100/project.mjs FIRST3_DIR   (FIRST3_DIR/{eval.err,run.json})
import { join } from 'node:path';
export const GATE_SECONDS = 9000, LIMIT_FACTOR = 1.5, HANG_FACTOR = 2, DEADLINE_SECONDS = 600, DOCUMENTS = 20, REST = 17;

export function project({ progressLines, run }) {
  // "ProposedEntities k/3 documents, E s elapsed, ...": elapsed from the mode's start.
  const done = progressLines.map(l => /^ProposedEntities (\d+)\/(\d+) documents, (\d+) s elapsed/.exec(l)).filter(Boolean)
    .map(m => ({ done: +m[1], total: +m[2], elapsed: +m[3] }));
  const elapsed = done.map(d => d.elapsed);
  const perDocument = elapsed.map((e, i) => e - (i ? elapsed[i - 1] : 0));
  const finished = perDocument.length;
  const runSeconds = run?.seconds ?? null;
  const lastElapsed = finished ? elapsed[finished - 1] : 0;
  // Setup: the run's seconds outside the mode's documents (load, cohort, report), known only when the run completed.
  const complete = finished === 3 && run?.exit === 0;
  const setup = complete ? runSeconds - lastElapsed : null;
  let mean, lowerBound = false;
  if (complete) mean = perDocument.reduce((a, b) => a + b, 0) / finished;
  else {
    // The running document has taken at least (wrapper end - setup unknown) - last finished elapsed; with no
    // setup measured, the whole run time counts toward documents, which keeps this a lower bound only if
    // setup is small against it (Tartu's setup was 11-17 s in H098 tier 2).
    const running = Math.max(0, (runSeconds ?? 0) - lastElapsed);
    mean = (lastElapsed + running) / (finished + 1);
    lowerBound = true;
  }
  const setupSeconds = setup ?? 0;
  const projection20 = setupSeconds + mean * DOCUMENTS;
  const projectionRest = setupSeconds + mean * REST;
  const branch = projection20 <= GATE_SECONDS ? 'rest_gold_on' : 'stop_and_count_gold_off';
  return { finished, per_document_seconds: perDocument, setup_seconds: setup, mean_document_seconds: mean, lower_bound: lowerBound,
    projection_20_seconds: projection20, projection_20_gpu_minutes: projection20 / 60, gate_seconds: GATE_SECONDS, branch,
    rest: branch === 'rest_gold_on' ? { projection_seconds: projectionRest, limit_seconds: Math.round(LIMIT_FACTOR * projectionRest),
      hang_seconds: Math.round(Math.max(DEADLINE_SECONDS, HANG_FACTOR * Math.max(...perDocument))) } : null };
}

if (import.meta.main) {
  const [dir] = Bun.argv.slice(2);
  if (!dir) throw new Error('usage: project.mjs FIRST3_DIR');
  const err = (await Bun.file(join(dir, 'eval.err')).exists()) ? await Bun.file(join(dir, 'eval.err')).text() : '';
  const run = (await Bun.file(join(dir, 'run.json')).exists()) ? await Bun.file(join(dir, 'run.json')).json() : null;
  console.log(JSON.stringify(project({ progressLines: err.split('\n').filter(l => l.startsWith('ProposedEntities ')), run })));
}
