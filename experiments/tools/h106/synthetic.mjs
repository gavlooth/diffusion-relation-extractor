#!/usr/bin/env bun
// Synthetic inputs for report.mjs (no model output is read): writes OUT_DIR/{control,terminal_t1,all_t1} for the
// 20 cohort record hashes, two trajectories per document, three slots per row, a joint stop at call 5 on
// every document, and one off-joint row (trajectory 1 stops at call 4) on the first document. CASE:
//   spread    control's answer slots hold a spread temperature-1 relation law (EMPTY 0.45, eight relations at
//             0.06875) and a decoding law equal to its single-factor prediction; terminal_t1 decodes at
//             control's temperature-1 law and draws a fact on every answer slot           -> SURVIVES
//   peaked    as spread, but the temperature-1 law has one relation at 0.5 above EMPTY 0.45 (prediction
//             below 1/2) while the decoding law still collapses               -> SURVIVES_BEYOND_SINGLE_FACTOR
//   no_draws  as spread, but terminal_t1 draws EMPTY everywhere                      -> KILLED
//   broken    as spread, but terminal_t1's terminal law differs from control's temperature-1 law -> NOT_MEASURED
// usage: bun experiments/tools/h106/synthetic.mjs CASE OUT_DIR
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { COHORT_HASHES, ENVIRONMENT, PINS, predicted } from './report.mjs';

const [kind, out] = Bun.argv.slice(2);
if (!['spread', 'peaked', 'no_draws', 'broken'].includes(kind) || !out) throw new Error('usage: synthetic.mjs spread|peaked|no_draws|broken OUT_DIR');
const unitLaw = kind === 'peaked' ? { p_no_relation: 0.45, above_1pct: [[3, 0.5], [4, 0.05]], mass_below_1pct: 0 }
  : { p_no_relation: 0.45, above_1pct: Array.from({ length: 8 }, (_, i) => [i + 1, 0.06875]), mass_below_1pct: 0 };
for (const setting of ['control', 'terminal_t1', 'all_t1']) {
  const dir = join(out, setting); mkdirSync(dir, { recursive: true });
  const lines = [], documents = [];
  COHORT_HASHES.forEach((hash, index) => {
    const id = `doc-${index}`;
    for (let call = 0; call <= 5; call++) {
      for (const trajectory of [0, 1]) {
        const stopCall = index === 0 && trajectory === 1 ? 4 : 5;
        if (call > stopCall) continue;
        lines.push({ kind: 'extract_opening', call, trajectory, terminal: call === stopCall, n_hat: 2, answer_slots: 2 });
        if (call === stopCall) for (let slot = 0; slot < 3; slot++) {
          const answer = slot < 2, joint = stopCall === 5, t1 = setting === 'terminal_t1' && joint;
          const unit = answer ? unitLaw : { p_no_relation: 0.9, above_1pct: [[1, 0.1]], mass_below_1pct: 0 };
          const temperature = t1 || setting === 'all_t1' ? 1 : 0.1;
          let decoding = predicted({ temperature: 0.1, unit }).value;
          if (kind === 'peaked' && answer) decoding = 0.9999;
          if (t1) decoding = kind === 'broken' ? unit.p_no_relation + 0.01 : unit.p_no_relation;
          const fact = t1 && answer && kind !== 'no_draws';
          lines.push({ kind: 'terminal_slot', row: trajectory, slot, p_no_relation: decoding, relation: 1, p_relation: 0.1, temperature, unit,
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
