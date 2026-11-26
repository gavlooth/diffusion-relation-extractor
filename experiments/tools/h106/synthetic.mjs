#!/usr/bin/env bun
// Synthetic inputs for report.mjs (no model output is read): writes OUT_DIR/{control,terminal_t1,all_t1} for the
// 20 cohort record hashes, two trajectories per document, three slots per row (two answer slots), a joint stop at
// call 5 on every document, and one off-joint row (trajectory 1 stops at call 4) on the first document. Terminal
// slots carry row = trajectory and the trajectory index unless the case says otherwise. CASE:
//   spread       control's answer slots hold a spread temperature-1 relation law (EMPTY 0.45, eight relations at
//                0.06875) and collapse at gamma 0.1; terminal_t1 decodes at control's temperature-1 law and
//                draws a fact on every answer slot                                          -> SURVIVES
//   peaked       as spread, but one relation at 0.5 above EMPTY 0.45 (the marginal-power heuristic falls below
//                1/2 while the decoding law collapses; reported only)                       -> SURVIVES
//   no_draws     as spread, but terminal_t1 draws EMPTY everywhere (R2 fails)               -> KILLED
//   no_collapse  as spread, but control's answer slots keep P_dec 0.6 (R1 fails)            -> KILLED
//   dominant     as spread, but the fresh document doc-3 has 40 slots per row, 39 of them answer slots kept at
//                P_dec 0.6: its 78 answer slots outweigh the other 13 fresh documents' 52 collapsed ones in the
//                pooled share (0.4), while the per-document mean (13/14) decides R1           -> SURVIVES
//   broken       as spread, but terminal_t1's terminal law differs from control's temperature-1 law (V2)
//                                                                                           -> NOT_MEASURED
//   missing_slots  as spread, but doc-5's joint-stop trajectory 0 logs no terminal slots in either setting
//                (the vacuous V2 the trajectory key must not let pass)                      -> NOT_MEASURED
//   shared_row   as spread, but every terminal slot of a document logs the same row (0): the join on trajectory
//                is unaffected                                                              -> SURVIVES
//   shared_row_no_trajectory  as shared_row, without the trajectory field                   -> NOT_MEASURED
//   shared_row_ambiguous      as shared_row, with every trajectory logged as 0 (duplicate keys) -> NOT_MEASURED
//   row_not_trajectory        row = trajectory + 4 (the second document of a batch), without the trajectory field
//                                                                                           -> NOT_MEASURED
//   wrong_trajectory          trajectory = actual + 2, naming a row with no terminal opening -> NOT_MEASURED
// usage: bun experiments/tools/h106/synthetic.mjs CASE OUT_DIR
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { COHORT_HASHES, ENVIRONMENT, PINS, marginalPower } from './report.mjs';

const CASES = { spread: 'SURVIVES', peaked: 'SURVIVES', no_draws: 'KILLED', no_collapse: 'KILLED', dominant: 'SURVIVES',
  broken: 'NOT_MEASURED', missing_slots: 'NOT_MEASURED', shared_row: 'SURVIVES', shared_row_no_trajectory: 'NOT_MEASURED',
  shared_row_ambiguous: 'NOT_MEASURED', row_not_trajectory: 'NOT_MEASURED', wrong_trajectory: 'NOT_MEASURED' };
const [kind, out] = Bun.argv.slice(2);
if (!(kind in CASES) || !out) throw new Error(`usage: synthetic.mjs ${Object.keys(CASES).join('|')} OUT_DIR`);
const unitLaw = kind === 'peaked' ? { p_no_relation: 0.45, above_1pct: [[3, 0.5], [4, 0.05]], mass_below_1pct: 0 }
  : { p_no_relation: 0.45, above_1pct: Array.from({ length: 8 }, (_, i) => [i + 1, 0.06875]), mass_below_1pct: 0 };
const emptyLaw = { p_no_relation: 0.9, above_1pct: [[1, 0.1]], mass_below_1pct: 0 };
const key = (trajectory) => {
  if (kind === 'shared_row') return { row: 0, trajectory };
  if (kind === 'shared_row_no_trajectory') return { row: 0 };
  if (kind === 'shared_row_ambiguous') return { row: 0, trajectory: 0 };
  if (kind === 'row_not_trajectory') return { row: trajectory + 4 };
  if (kind === 'wrong_trajectory') return { row: trajectory, trajectory: trajectory + 2 };
  return { row: trajectory, trajectory };
};
for (const setting of ['control', 'terminal_t1', 'all_t1']) {
  const dir = join(out, setting); mkdirSync(dir, { recursive: true });
  const lines = [], documents = [];
  COHORT_HASHES.forEach((hash, index) => {
    const id = `doc-${index}`, dominant = kind === 'dominant' && index === 3, slots = dominant ? 40 : 3, answers = dominant ? 39 : 2;
    for (let call = 0; call <= 5; call++) {
      for (const trajectory of [0, 1]) {
        const stopCall = index === 0 && trajectory === 1 ? 4 : 5;
        if (call > stopCall) continue;
        lines.push({ kind: 'extract_opening', call, trajectory, slots, newborns: 0, terminal: call === stopCall, n_hat: 2, answer_slots: 2 });
        if (call !== stopCall || (kind === 'missing_slots' && index === 5 && trajectory === 0)) continue;
        for (let slot = 0; slot < slots; slot++) {
          const answer = slot < answers, joint = stopCall === 5, t1 = setting === 'terminal_t1' && joint;
          const unit = answer ? unitLaw : emptyLaw;
          const temperature = t1 || setting === 'all_t1' ? 1 : 0.1;
          let decoding = marginalPower({ temperature: 0.1, unit }).value;
          if (kind === 'peaked' && answer) decoding = 0.9999;
          if (answer && (kind === 'no_collapse' || dominant)) decoding = 0.6;
          if (t1) decoding = kind === 'broken' ? unit.p_no_relation + 0.01 : unit.p_no_relation;
          const fact = t1 && answer && kind !== 'no_draws';
          lines.push({ kind: 'terminal_slot', ...key(trajectory), slot, p_no_relation: decoding, relation: 1, p_relation: 0.1, temperature, unit,
            endpoints: [], hidden: [true, true, true, true, true], draw: { relation: fact ? 1 : 0, subject: [0, 1], object: [2, 3] } });
        }
      }
      const pooled = setting === 'terminal_t1' && call === 5 && kind !== 'no_draws' ? [[[0, 1], 'r', [2, 3], 0.5, true, false]] : [];
      lines.push({ kind: 'extract_readout', call, document: id, pooled, answer_facts: 0 });
    }
    documents.push({ id, record_sha256: hash, diffusion: { termination: 'futility_stop', steps: [{ step: 1, counts: [0, 0, 3] }, { step: 6, counts: [0, 0, 3] }] } });
  });
  writeFileSync(join(dir, 'eval.err'), lines.map(l => JSON.stringify(l)).join('\n') + '\n');
  writeFileSync(join(dir, 'report.json'), JSON.stringify({ modes: { proposed_entities: { documents } } }));
  writeFileSync(join(dir, 'provenance.json'), JSON.stringify({ setting, environment: ENVIRONMENT[setting], ...PINS }));
  writeFileSync(join(dir, 'run.json'), JSON.stringify({ exit: 0, seconds: 60, gpu_minutes: 1, timed_out: false }));
  writeFileSync(join(dir, 'locks.json'), JSON.stringify({ synthetic: true }));
  writeFileSync(join(dir, 'budget-line.json'), JSON.stringify({ start: '2026-01-01T00:00:00Z', end: '2026-01-01T00:01:00Z', minutes: 1, entries: [], note: `synthetic ${kind} ${setting}` }));
}
