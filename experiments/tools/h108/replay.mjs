// H108 tests[1] (b): offline replay of the zero-residual old baseline (control, old-zero) and the zero-residual new
// baseline (treatment, new-zero) on identical saved states of the H107 20-minute look's candidate arm. Reads saved
// files only. Both arms' laws, draws, F*, cut, executed openings and next level come from reference.mjs, the
// functions tests[0] (a1) verifies.
//   state: one pressure trace (report.json refinement.steps[s].pressure[], step s = opening call s - 1) joined to the
//          extract_opening line of the same document, call and trajectory (eval.err); the join must agree on level,
//          n-hat and slots.
//   control: restricted H062 prior at the recorded n-hat; its decision must reproduce the archived prior_* fields
//            (the validity check) before any comparison is reported.
//   treatment: NegBin(k + n, t q) with n = slots - empty_mass (unrounded) and t the recorded level; n-hat, capacity,
//              uniforms, U, stalled and the call-cap flag are the recorded ones.
//   crossing: per trajectory and arm, the first state with c* = 0 among states before futility (stalled >= 2), the
//             call cap or exhausted capacity; with diffusion.pressure's missing (distinct trusted facts not yet fully
//             revealed) and U there; an explicit null when none.
// After a changed next level later saved states are common-state comparisons, not simulated treatment outcomes.
// usage: bun experiments/tools/h108/replay.mjs --look LOOK_CANDIDATE_DIR --records RECORDS_JSONL --out OUT.json
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseLog } from '../h106/report.mjs';
import { decide, h070TotalCountLogMasses, levelMassBeyondCapacity, levelPosteriorLaw, nbFromMasses, priorMassBeyondCapacity, restrictedPriorLaw } from './reference.mjs';

// The validity check reproduces archived f64 values computed by the same arithmetic in Rust.
const ARCHIVE_TOLERANCE = 1e-12;

const close = (a, b) => Math.abs(a - b) <= ARCHIVE_TOLERANCE * Math.max(1, Math.abs(b));

export function validity(control, trace, law) {
  const problems = [];
  const same = (what, ok) => { if (!ok) problems.push(what); };
  same('prior_probabilities', trace.prior_probabilities.length === law.length && law.every((p, i) => close(p, trace.prior_probabilities[i])));
  same('prior_count_draws', JSON.stringify(control.draws) === JSON.stringify(trace.prior_count_draws));
  same('prior_expected_f1', close(control.expectedF1, trace.prior_expected_f1));
  same('prior_tail_cut', control.tailCut === trace.prior_tail_cut);
  same('prior_kind', control.kind === trace.prior_kind);
  same('prior_openings', control.openings === trace.prior_openings);
  same('prior_next_level', close(control.nextLevel, trace.prior_next_level));
  same('prior_executed_openings', control.executed.openings === trace.prior_executed_openings);
  same('prior_executed_next_level', close(control.executed.nextLevel, trace.prior_executed_next_level));
  return problems;
}

const summary = d => ({ kind: d.kind, tail_cut: d.tailCut, expected_missing: d.expectedMissing, expected_f1: d.expectedF1, p_zero: d.law[0],
  openings: d.openings, next_level: d.nextLevel, executed_openings: d.executed.openings, executed_next_level: d.executed.nextLevel,
  terminal: d.executed.terminal, futile: d.futile, capacity: d.capacity });

export function replay({ reports, logs, records }) {
  const documents = [], validityProblems = [];
  let statesChecked = 0;
  for (const doc of reports) {
    const record = records.get(doc.id);
    if (!record) throw new Error(`no record for ${doc.id}`);
    const bytes = Buffer.byteLength(record.text, 'utf8');
    const log = logs.get(doc.id);
    if (!log) throw new Error(`no log for ${doc.id}`);
    const openings = new Map(log.openings.map(o => [`${o.call}:${o.trajectory}`, o]));
    const missing = new Map((doc.diffusion?.pressure ?? []).map(p => [`${p.call}:${p.trajectory}`, p.missing]));
    let masses = null, nb = null;
    const trajectories = new Map();
    for (const step of doc.refinement.steps) for (const trace of step.pressure ?? []) {
      const call = step.step - 1, opening = openings.get(`${call}:${trace.trajectory}`);
      if (!opening) throw new Error(`${doc.id}: no extract_opening for call ${call} trajectory ${trace.trajectory}`);
      if (opening.level !== trace.level || opening.n_hat !== trace.n_hat || opening.slots !== trace.existing_slots)
        throw new Error(`${doc.id}: call ${call} trajectory ${trace.trajectory}: the opening line and the pressure trace disagree`);
      masses ??= h070TotalCountLogMasses(doc.source, doc.language, bytes, trace.max_slots);
      nb ??= nbFromMasses(masses);
      const remaining = trace.max_slots - trace.existing_slots;
      const state = { uniforms: trace.count_uniforms, nHat: trace.n_hat, existingSlots: trace.existing_slots, maxSlots: trace.max_slots,
        level: trace.level, contentChange: trace.content_change, stalled: trace.stalled, atCallCap: trace.at_call_cap };
      const controlLaw = restrictedPriorLaw(masses, trace.n_hat, remaining);
      const control = { ...decide(controlLaw, state, priorMassBeyondCapacity(masses, trace.n_hat, remaining)), law: controlLaw };
      statesChecked++;
      const problems = validity(control, trace, controlLaw);
      if (!close(priorMassBeyondCapacity(masses, trace.n_hat, remaining), trace.prior_mass_beyond_capacity)) problems.push('prior_mass_beyond_capacity');
      if (problems.length) validityProblems.push({ document: doc.id, call, trajectory: trace.trajectory, fields: problems });
      const n = opening.slots - opening.empty_mass;
      const treatmentLaw = levelPosteriorLaw(nb, n, trace.level, remaining);
      const treatment = { ...decide(treatmentLaw, state, levelMassBeyondCapacity(nb, n, trace.level, remaining)), law: treatmentLaw };
      const row = { call, step: step.step, level: trace.level, n_hat: trace.n_hat, n, slots: trace.existing_slots, u: trace.content_change,
        stalled: trace.stalled, at_call_cap: trace.at_call_cap, capacity_reached: trace.capacity_reached,
        eligible: trace.stalled < 2 && !trace.at_call_cap && !trace.capacity_reached, missing: missing.get(`${step.step}:${trace.trajectory}`) ?? null,
        control: summary(control), treatment: summary(treatment),
        fitted_reference: { kind: trace.kind, tail_cut: trace.tail_cut, openings: trace.openings, next_level: trace.next_level,
          executed_openings: trace.executed_openings, executed_next_level: trace.executed_next_level } };
      row.changed = { executed_openings: row.control.executed_openings !== row.treatment.executed_openings,
        stop: row.control.terminal !== row.treatment.terminal || row.control.kind !== row.treatment.kind,
        next_level: row.control.executed_next_level !== row.treatment.executed_next_level, zero_cut: (row.control.tail_cut === 0) !== (row.treatment.tail_cut === 0) };
      if (!trajectories.has(trace.trajectory)) trajectories.set(trace.trajectory, []);
      trajectories.get(trace.trajectory).push(row);
    }
    const crossing = (rows, arm) => {
      for (const row of rows) {
        if (!row.eligible) break;
        if (row[arm].tail_cut === 0) return { call: row.call, step: row.step, level: row.level, n_hat: row.n_hat, n: row.n, u: row.u, missing: row.missing,
          decision: row[arm], blocked_by_u: row.u >= 0.5, ...(arm === 'treatment' ? { control_on_same_state: row.control } : {}) };
      }
      return null;
    };
    const perTrajectory = [...trajectories.entries()].sort((a, b) => a[0] - b[0]).map(([trajectory, rows]) => {
      rows.sort((a, b) => a.call - b.call);
      const eligible = rows.filter(r => r.eligible);
      const control = crossing(rows, 'control'), treatment = crossing(rows, 'treatment');
      return { trajectory, states: rows.length, eligible_states: rows.findIndex(r => !r.eligible) < 0 ? rows.length : rows.findIndex(r => !r.eligible),
        recorded_end: rows.at(-1).fitted_reference.kind, control_crossing: control, treatment_crossing: treatment,
        treatment_only: !!treatment && !control,
        changed_states: ['executed_openings', 'stop', 'next_level', 'zero_cut'].reduce((o, k) => ({ ...o, [k]: rows.filter(r => r.eligible && r.changed[k]).length }), {}),
        changed_states_all: ['executed_openings', 'stop', 'next_level', 'zero_cut'].reduce((o, k) => ({ ...o, [k]: rows.filter(r => r.changed[k]).length }), {}),
        rows, eligible_count: eligible.length };
    });
    documents.push({ id: doc.id, source: doc.source, language: doc.language, bytes, trusted_count: doc.diffusion?.trusted_count ?? null,
      prior: nb && { k: nb.k, q: nb.q, mu0: nb.mu0 }, trajectories: perTrajectory,
      control_trajectories_with_crossing: perTrajectory.filter(t => t.control_crossing).length,
      treatment_trajectories_with_crossing: perTrajectory.filter(t => t.treatment_crossing).length,
      treatment_only_crossings: perTrajectory.filter(t => t.treatment_only).length });
  }
  const changed = k => documents.flatMap(d => d.trajectories).reduce((s, t) => s + t.changed_states[k], 0);
  return { states_checked: statesChecked, validity: { reproduced: validityProblems.length === 0, problems: validityProblems },
    totals: { documents: documents.length, trajectories: documents.reduce((s, d) => s + d.trajectories.length, 0),
      control_trajectories_with_crossing: documents.reduce((s, d) => s + d.control_trajectories_with_crossing, 0),
      treatment_trajectories_with_crossing: documents.reduce((s, d) => s + d.treatment_trajectories_with_crossing, 0),
      treatment_only_crossings: documents.reduce((s, d) => s + d.treatment_only_crossings, 0),
      eligible_states_changed: { executed_openings: changed('executed_openings'), stop: changed('stop'), next_level: changed('next_level'), zero_cut: changed('zero_cut') } },
    documents };
}

export function load(lookDir, recordsPath) {
  const reports = [], logs = new Map();
  for (const chunk of readdirSync(lookDir).filter(d => existsSync(join(lookDir, d, 'report.json'))).sort()) {
    for (const doc of JSON.parse(readFileSync(join(lookDir, chunk, 'report.json'), 'utf8')).modes.proposed_entities.documents) reports.push(doc);
    for (const [id, log] of parseLog(readFileSync(join(lookDir, chunk, 'eval.err'), 'utf8'))) logs.set(id, log);
  }
  const records = new Map(readFileSync(recordsPath, 'utf8').split('\n').filter(l => l.trim()).map(l => JSON.parse(l)).map(r => [r.id, r]));
  return { reports, logs, records };
}

if (import.meta.main) {
  const args = Bun.argv.slice(2), value = name => { const i = args.indexOf(name); return i < 0 ? null : args[i + 1]; };
  const [look, recordsPath, out] = ['--look', '--records', '--out'].map(value);
  if (!look || !recordsPath || !out) throw new Error('usage: replay.mjs --look LOOK_CANDIDATE_DIR --records RECORDS_JSONL --out OUT.json');
  const result = replay(load(look, recordsPath));
  writeFileSync(out, JSON.stringify(result, null, 1) + '\n');
  console.log(JSON.stringify({ states_checked: result.states_checked, reproduced: result.validity.reproduced, validity_problems: result.validity.problems.length, ...result.totals }));
}
