// Three-document check beside every validation row of a training run.
//
// Watches RUN_DIR/validation/<step>/summary.txt. For each step at or after FIRST_STEP that has a
// summary and is not yet in RUN_DIR/validation/three-documents.jsonl, it runs the run's own
// bin/eval_modes on RUN_DIR/snapshots/<step> over the three-document cohort with EVAL_SCRIPT (which
// takes the runner and GPU locks the driver uses, so it never runs beside a training update or a
// validation), scores the trace with kept-fields.mjs, and appends one line:
// {step, tp, fp, f1_first, f1_last, gold_log_p_first, gold_log_p_last, kept_sets, kept_sets_right,
//  kept_sets_right_share, facts_per_document, calls_per_trajectory, seconds}.
// It stops when RUN_DIR/STOP-THREE-DOCUMENTS exists.
//
// Usage: bun three-document-watch.mjs RUN_DIR FIRST_STEP EVAL_SCRIPT COHORT_JSON REFERENCE_DIR TOOLS_DIR
//   EVAL_SCRIPT: EVALUATOR BUNDLE OUT_JSON COHORT DOCUMENTS (work/h169-run.sh)
//   REFERENCE_DIR holds reference.json, relations.json and labels.json for kept-fields.mjs
import { existsSync, readdirSync, readFileSync, appendFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const [runDir, firstStep, evalScript, cohort, referenceDir, toolsDir] = process.argv.slice(2);
if (!toolsDir) throw Error('usage: three-document-watch.mjs RUN_DIR FIRST_STEP EVAL_SCRIPT COHORT_JSON REFERENCE_DIR TOOLS_DIR');
const validation = join(runDir, 'validation');
const out = join(validation, 'three-documents.jsonl');
const work = join(validation, 'three-documents');
mkdirSync(work, { recursive: true });
const done = () => new Set(existsSync(out)
  ? readFileSync(out, 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line).step) : []);
const pending = () => readdirSync(validation).filter(name => /^\d+$/.test(name)).map(Number)
  .filter(step => step >= Number(firstStep) && existsSync(join(validation, String(step), 'summary.txt'))
    && existsSync(join(runDir, 'snapshots', String(step))) && !done().has(step))
  .sort((a, b) => a - b);

async function check(step) {
  const result = join(work, `${step}.json`);
  const started = Date.now();
  const run = Bun.spawnSync([evalScript, join(runDir, 'bin', 'eval_modes'), join(runDir, 'snapshots', String(step)), result, cohort, '3']);
  if (run.exitCode !== 0) throw Error(`evaluation of ${step} exited ${run.exitCode}: ${run.stderr.toString().slice(-500)}`);
  const seconds = (Date.now() - started) / 1000;
  const scored = Bun.spawnSync([process.execPath, join(toolsDir, 'kept-fields.mjs'), `${result}.trace.log`,
    join(referenceDir, 'reference.json'), join(referenceDir, 'relations.json'), join(referenceDir, 'labels.json')]);
  if (scored.exitCode !== 0) throw Error(`kept-fields.mjs on ${step} exited ${scored.exitCode}`);
  const kept = JSON.parse(scored.stdout.toString());
  const overall = JSON.parse(readFileSync(result, 'utf8')).modes.proposed_entities.overall;
  const pair = overall.diffusion.paired_first_last;
  appendFileSync(out, JSON.stringify({ step, tp: overall.counts.tp, fp: overall.counts.fp,
    f1_first: pair.first.f1, f1_last: pair.terminal.f1,
    gold_log_p_first: pair.first.fixed_target_gold_log_p, gold_log_p_last: pair.terminal.fixed_target_gold_log_p,
    kept_sets: kept.ordinary.sets, kept_sets_right: kept.ordinary.sets_right, kept_sets_right_share: kept.ordinary.sets_jointly_right_share,
    facts_per_document: pair.terminal.emitted_facts_per_document, calls_per_trajectory: kept.calls_per_trajectory, seconds }) + '\n');
}

while (!existsSync(join(runDir, 'STOP-THREE-DOCUMENTS'))) {
  for (const step of pending()) await check(step);
  await Bun.sleep(60_000);
}
