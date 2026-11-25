#!/usr/bin/env bun
// H082 decision (H081 with the critic's R1 and R2): one profiled update under the registered 0.5 mix from
// H080's warmed checkpoint (step 8088), judged against the measured reference (the same kind of update
// from unwarmed 8064 did not finish in 1,260 s). Prints one JSON decision on stdout.
// Usage: bun experiments/tools/h081/decide.mjs ENTRY 0 REPORTS_DIR
//   REPORTS_DIR/{train.json,metrics.jsonl,phases.jsonl,current-batch.json,convert.log,opening-trace.jsonl,
//                exposure-calls.jsonl,component-profile.jsonl}
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { validateEntryFile } from '../validate-entry.mjs';

export const START = 8088, MODEL_SHA256 = '18cd78e8c9e272d1607c520b72b42f7054262a5ed06de22a84d80d150829319f', HANG_SECONDS = 1260;
// Sizing unit, not a gate: one forward-branch-only update on real 8064 (H077 tier 2).
export const FORWARD_ONLY_UPDATE_SECONDS = 157.47;
const fail = message => { throw new Error(message); };
const number = x => typeof x === 'number' && Number.isFinite(x);
const sum = xs => xs.reduce((a, b) => a + b, 0);

// R2: how each own row's exposure ended. The opening traces of each own-trajectory microbatch are contiguous,
// and a new microbatch starts when a row restarts at call 0 after later calls were seen. In the exposure loop
// a row stops after its last traced call because its slots reached max_slots (capacity, checked first as in
// document_termination), the opening rule stopped it (natural stop, the trace's terminal), it used the last
// call the cap leaves to exposure (call cap: calls + 1 < max_calls fails), it had no slot and opened none,
// or its level reached its sampled level. A row still advancing when an unfinished run was cut has not ended.
export function ownRows(traces, { maxSlots, maxCalls, finished }) {
  const segments = []; let later = false;
  for (const t of traces) {
    if (!segments.length || (later && t.call === 0)) { segments.push(new Map()); later = false; }
    if (t.call > 0) later = true;
    const rows = segments[segments.length - 1];
    if (!rows.has(t.row)) rows.set(t.row, []);
    rows.get(t.row).push(t);
  }
  return segments.flatMap((rows, microbatch) => {
    const lastCall = Math.max(...[...rows.values()].flat().map(t => t.call));
    return [...rows.values()].map(calls => {
      const last = calls[calls.length - 1], slots = last.slots + last.newborns;
      const end = slots >= maxSlots ? 'capacity' : last.terminal ? 'natural_stop' : last.call + 2 >= maxCalls ? 'call_cap'
        : slots === 0 ? 'no_slots' : !finished && last.call === lastCall ? 'not_ended' : 'sampled_level';
      return { microbatch, row: last.row, exposure_calls: calls.length, last_call: last.call, slots_at_end: slots,
        fact_target_slots_at_last_call: last.fact_target_slots, n_hat_at_last_call: last.n_hat, empty_mass_at_last_call: last.empty_mass,
        level_after_last_call: last.next_level, end };
    });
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

// R1: any failure, skip or second attempt at step 8088 means the measured batch may not be the one reported.
function failures(metrics, phases, currentBatch) {
  const at = r => r.step === START;
  const records = [
    ...metrics.filter(r => at(r) && ['skipped_batch', 'state_failure'].includes(r.kind)),
    ...phases.filter(r => at(r) && (r.kind === 'microbatch_failed' || (r.kind === 'microbatch_objective_complete' && r.attempt >= 2))),
  ];
  return records.map(r => ({ kind: r.kind === 'microbatch_objective_complete' ? 'second_attempt' : r.kind, microbatch: r.microbatch ?? null,
    error: r.error ?? r.reason ?? null, batch: r.batch ?? (currentBatch?.step === START ? currentBatch.batch_hash : null) }));
}

export function decide({ run, metrics, phases, currentBatch, convertLog, traces, exposures, profiles }) {
  const start = metrics.find(m => m.kind === 'start'), step = metrics.find(m => m.kind === 'step');
  const options = start?.options ?? {};
  const pass = step?.denoising?.denoising_pass ?? {};
  const copied = /model\.bpk sha256 ([0-9a-f]{64})/.exec(convertLog)?.[1] ?? null;
  const finished = run.exit === 0 && step?.step === START + 1 && number(step.loss) && number(step.gradient_norm);
  const rows = ownRows(traces, { maxSlots: options.max_slots, maxCalls: options.max_calls, finished });
  const ownDocuments = step ? pass.own_documents ?? 0 : null;
  const failed = failures(metrics, phases, currentBatch);
  const checks = {
    starts_at_8088: start?.step === START,
    copied_model_is_h080_warmed: copied === MODEL_SHA256,
    step_8088_runs_the_registered_mix: options.exposure_own_probability === 0.5
      && !(START >= options.exposure_warmup_start_step && START < options.exposure_warmup_start_step + options.exposure_warmup_updates),
    own_trajectory_document_present: step ? ownDocuments >= 1 : traces.length > 0,
    no_failure_skip_or_second_attempt_at_8088: failed.length === 0,
  };
  const ends = Object.fromEntries(['sampled_level', 'natural_stop', 'capacity', 'call_cap', 'no_slots', 'not_ended']
    .map(end => [end, rows.filter(r => r.end === end).length]));
  const atCeiling = ends.capacity + ends.call_cap;
  const facts = {
    exit: run.exit, process_seconds: run.seconds, hang_timeout_seconds: HANG_SECONDS,
    ended_by_time_limit: run.exit === 124 || run.exit === 137 || run.timed_out === true,
    step: step?.step ?? null, update_seconds: step?.seconds ?? null,
    forward_only_update_seconds_for_sizing: FORWARD_ONLY_UPDATE_SECONDS,
    update_over_forward_only: number(step?.seconds) ? step.seconds / FORWARD_ONLY_UPDATE_SECONDS : null,
    loss: step?.loss ?? null, gradient_norm: step?.gradient_norm ?? null,
    count_nll: pass.count_nll ?? null, count_targets: pass.count_targets ?? null, documents: pass.documents ?? null, own_documents: ownDocuments,
    forward_documents: step && number(pass.documents) ? pass.documents - ownDocuments : null,
    capacity_exits: pass.capacity_exits ?? null, call_cap_exits: pass.call_cap_exits ?? null, missing_beyond_capacity: pass.missing_beyond_capacity ?? null,
    natural_stops: pass.natural_stops ?? null, openings: pass.openings ?? null, slots: step?.slots ?? null,
    peak_committed_bytes: step?.cuda_memory?.peak_committed_bytes ?? null,
    exposure_calls: exposures.length, exposure_seconds: sum(exposures.map(e => e.seconds)), exposure_operations: sum(exposures.map(e => e.operations)),
    widest_slots: exposures.length ? Math.max(...exposures.map(e => e.widest_slots)) : null,
    own_rows: rows.length, own_row_ends: ends, own_rows_at_ceiling: atCeiling,
    component_operations: sum(profiles.map(p => p.operations)), components: components(profiles),
    failures: failed,
  };
  const reported = { own_rows: rows, exposure_calls: exposures };
  let verdict, reason;
  if (!Object.values(checks).every(Boolean)) { verdict = 'NOT_MEASURED'; reason = 'a run check failed'; }
  else if (finished && atCeiling * 2 > rows.length) {
    verdict = 'FINISHES_AT_CEILING';
    reason = 'the update completed, but more than half of the own rows ended at capacity or the call cap: the overshoot goes to its own entry first; the paired training entry is not unlocked';
  }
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
  // A killed run can leave its last line cut; any other line that does not parse is an error.
  const lines = async name => (await text(name)).split('\n').filter(Boolean).flatMap((line, i, all) => {
    try { return [JSON.parse(line)]; } catch (error) { if (i === all.length - 1) return []; throw error; }
  });
  const batch = await text('current-batch.json');
  const decided = decide({ run: JSON.parse(await text('train.json') || fail('train.json missing')), metrics: await lines('metrics.jsonl'),
    phases: await lines('phases.jsonl'), currentBatch: batch ? JSON.parse(batch) : null,
    convertLog: await text('convert.log'), traces: await lines('opening-trace.jsonl'), exposures: await lines('exposure-calls.jsonl'),
    profiles: await lines('component-profile.jsonl') });
  console.log(JSON.stringify({ id: entry.id, test_index: 0, tier: 1, ...decided,
    decided_at: new Date().toISOString(), entry_commit: commit, entry_sha256: entrySha, reports_dir: dir }));
}
