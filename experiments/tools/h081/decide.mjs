#!/usr/bin/env bun
// H081 decision: one profiled update under the registered 0.5 mix from H080's warmed checkpoint (step 8088),
// judged against the measured reference (the same kind of update from unwarmed 8064 did not finish in
// 1,260 s). Prints one JSON decision on stdout.
// Usage: bun experiments/tools/h081/decide.mjs ENTRY 0 REPORTS_DIR
//   REPORTS_DIR/{train.json,metrics.jsonl,convert.log,opening-trace.jsonl,exposure-calls.jsonl,component-profile.jsonl}
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { validateEntryFile } from '../validate-entry.mjs';

export const START = 8088, MODEL_SHA256 = '18cd78e8c9e272d1607c520b72b42f7054262a5ed06de22a84d80d150829319f', HANG_SECONDS = 1260;
const fail = message => { throw new Error(message); };
const number = x => typeof x === 'number' && Number.isFinite(x);
const sum = xs => xs.reduce((a, b) => a + b, 0);

// Own rows of the update: the opening traces of each own-trajectory microbatch are contiguous, and a new
// microbatch starts when a row restarts at call 0 after later calls were seen.
function ownRows(traces) {
  const rows = new Map(); let microbatch = 0, later = false;
  for (const t of traces) {
    if (later && t.call === 0) { microbatch++; later = false; }
    if (t.call > 0) later = true;
    const key = `${microbatch}:${t.row}`;
    if (!rows.has(key)) rows.set(key, []);
    rows.get(key).push(t);
  }
  return [...rows].map(([key, calls]) => {
    const last = calls[calls.length - 1];
    return { microbatch: Number(key.split(':')[0]), row: last.row, calls: calls.length, last_call: last.call, slots_at_last_call: last.slots,
      fact_target_slots_at_last_call: last.fact_target_slots, n_hat_at_last_call: last.n_hat, empty_mass_at_last_call: last.empty_mass,
      level_after_last_call: last.next_level, terminal: last.terminal };
  });
}

function components(profiles) {
  const out = {};
  for (const p of profiles) {
    out[p.name] ??= { seconds: 0, operations: 0, count: 0 };
    out[p.name].seconds += p.seconds; out[p.name].operations += p.operations; out[p.name].count++;
  }
  return Object.fromEntries(Object.entries(out).sort((a, b) => b[1].seconds - a[1].seconds));
}

export function decide({ run, metrics, convertLog, traces, exposures, profiles }) {
  const start = metrics.find(m => m.kind === 'start'), step = metrics.find(m => m.kind === 'step');
  const options = start?.options ?? {};
  const pass = step?.denoising?.denoising_pass ?? {};
  const copied = /model\.bpk sha256 ([0-9a-f]{64})/.exec(convertLog)?.[1] ?? null;
  const rows = ownRows(traces);
  const ownDocuments = step ? pass.own_documents ?? 0 : null;
  const checks = {
    starts_at_8088: start?.step === START,
    copied_model_is_h080_warmed: copied === MODEL_SHA256,
    step_8088_runs_the_registered_mix: options.exposure_own_probability === 0.5
      && !(START >= options.exposure_warmup_start_step && START < options.exposure_warmup_start_step + options.exposure_warmup_updates),
    own_trajectory_document_present: step ? ownDocuments >= 1 : traces.length > 0,
  };
  const facts = {
    exit: run.exit, process_seconds: run.seconds, hang_timeout_seconds: HANG_SECONDS,
    ended_by_time_limit: run.exit === 124 || run.exit === 137 || run.timed_out === true,
    step: step?.step ?? null, update_seconds: step?.seconds ?? null, loss: step?.loss ?? null, gradient_norm: step?.gradient_norm ?? null,
    count_nll: pass.count_nll ?? null, count_targets: pass.count_targets ?? null, documents: pass.documents ?? null, own_documents: ownDocuments,
    capacity_exits: pass.capacity_exits ?? null, call_cap_exits: pass.call_cap_exits ?? null, missing_beyond_capacity: pass.missing_beyond_capacity ?? null,
    natural_stops: pass.natural_stops ?? null, openings: pass.openings ?? null, slots: step?.slots ?? null,
    peak_committed_bytes: step?.cuda_memory?.peak_committed_bytes ?? null,
    exposure_calls: exposures.length, exposure_seconds: sum(exposures.map(e => e.seconds)), exposure_operations: sum(exposures.map(e => e.operations)),
    widest_slots: exposures.length ? Math.max(...exposures.map(e => e.widest_slots)) : null,
    calls_per_own_row: rows.map(r => r.calls), slots_per_own_row: rows.map(r => r.slots_at_last_call),
    component_operations: sum(profiles.map(p => p.operations)), components: components(profiles),
  };
  const reported = { own_rows_at_last_exposure_call: rows, exposure_calls: exposures };
  const finished = run.exit === 0 && step?.step === START + 1 && number(step.loss) && number(step.gradient_norm);
  let verdict, reason;
  if (!Object.values(checks).every(Boolean)) { verdict = 'NOT_MEASURED'; reason = 'a run check failed'; }
  else if (finished) { verdict = 'FINISHES'; reason = 'the update completed with finite loss and gradient norm inside the hang timeout'; }
  else if (facts.ended_by_time_limit) { verdict = 'NOT_FINISHED_IN_1260_S'; reason = 'the hang timeout ended the run: cost at least 1,260 s; the warm-up as built does not make mixed training affordable'; }
  else { verdict = 'NOT_MEASURED'; reason = `the run ended before the hang timeout without a finished finite update (exit ${run.exit})`; }
  return { verdict, reason, run_checks: { passed: Object.values(checks).every(Boolean), checks }, ...facts, reported };
}

if (import.meta.main) {
  const [entryPath, test, dir] = Bun.argv.slice(2);
  if (!entryPath || test !== '0' || !dir) fail('usage: decide.mjs ENTRY 0 REPORTS_DIR');
  const { entry, commit } = await validateEntryFile(entryPath);
  const entrySha = createHash('sha256').update(await Bun.file(entryPath).bytes()).digest('hex');
  const text = async name => (await Bun.file(join(dir, name)).exists()) ? await Bun.file(join(dir, name)).text() : '';
  const lines = async name => (await text(name)).split('\n').filter(Boolean).map(line => JSON.parse(line));
  const decided = decide({ run: JSON.parse(await text('train.json') || fail('train.json missing')), metrics: await lines('metrics.jsonl'),
    convertLog: await text('convert.log'), traces: await lines('opening-trace.jsonl'), exposures: await lines('exposure-calls.jsonl'),
    profiles: await lines('component-profile.jsonl') });
  console.log(JSON.stringify({ id: entry.id, test_index: 0, tier: 1, ...decided,
    decided_at: new Date().toISOString(), entry_commit: commit, entry_sha256: entrySha, reports_dir: dir }));
}
