#!/usr/bin/env bun
// H106 tier 2 decision: the terminal EMPTY-collapse check over OUT_DIR/{control,terminal_t1,all_t1} (run.sh).
// Definitions (computable; thresholds from the entry):
//   documents      the 20 report-cohort records, identified by record hash (COHORT_HASHES). EARLIER are the six
//                  documents the stopped pre-registration attempt ran (setting A); FRESH are the other 14.
//   terminal slot  a `terminal_slot` line (abba28ab/400f9a8f logging), attributed to the document of the next
//                  `extract_readout` line; P_dec = its decoding-law p_no_relation, P_1 = its temperature-1
//                  unit.p_no_relation, gamma = its logged temperature.
//   stop call of a row: the call of the row's first `extract_opening` line with terminal = true. A row is a
//                  joint-stop row when every `extract_opening` line at its stop call has terminal = true (the
//                  switch's rule: every advancing row stops at that call); other rows are off-joint rows.
//   answer slot    P_1 < 1/2.  collapsed: P_dec >= 0.999.  drawn: draw.relation != NO_RELATION (index 0).
//   predicted      P_pred = e^(1/gamma) / (e^(1/gamma) + sum over logged relations above 1% of p^(1/gamma)), e = P_1;
//                  the relations below 1% add at most mass_below * 0.01^(1/gamma - 1) (reported).
//   log-odds excess  logit(P_dec) - logit(P_pred), both clamped to [1e-7, 1 - 1e-7] (f32 resolution; clamped counted).
// Validity (terminal_t1 against control; any failure is NOT_MEASURED):
//   V1 per document: every extract_opening line, and every extract_readout line before the document's last call,
//      equal as JSON values in both settings (the states up to the stopping call are the same);
//   V2 per joint-stop row: terminal_t1 logs gamma = 1 on every slot, the same slots as control, and
//      |P_dec(terminal_t1) - P_1(control)| <= 1e-4 on every slot;
//   V3 control logs gamma = 0.1 on every slot and the unit law with above_1pct on every slot.
// Readings:
//   R1 (control, FRESH documents, all rows): answer slots >= 10, and the collapsed share among them > 1/2.
//   R2 (terminal_t1 against control, all 20 documents, joint-stop rows): drawn slots and pooled legal facts
//      (last readout's pooled list, legal = true) both strictly larger in terminal_t1, summed over documents.
//      Readout emission is reported beside it; a document whose terminal_t1 pool holds legal facts while it
//      emits none is recorded as "readout drops drawn facts". Not part of any verdict.
//   R4 (control, FRESH documents, answer slots): prediction and observation on the same side of 1/2 on more
//      than 9 in 10 slots. The log-odds excess (median, quartiles, per document) is always reported.
//   Treatment 2 (all_t1) and the EARLIER six documents' R1 and R4 are reported, not decided on.
// Verdict precedence: NOT_MEASURED (a control or terminal_t1 run missing, exit != 0 or timed out; a pinned hash
// differs; the documents are not exactly the 20 cohort records; V1-V3 fail; fewer than 10 FRESH answer slots)
// before KILLED (R1 or R2 fails) before SURVIVES (R4 holds) or SURVIVES_BEYOND_SINGLE_FACTOR (R4 fails).
// Setting A's files are read only with --reproduction DIR, after their pinned hashes match, to report whether the
// regenerated control reproduces them; no reading uses them.
// Usage: DRE_EXPERIMENTS_ROOT=DIR bun experiments/tools/h106/report.mjs ENTRY OUT_DIR [--reproduction A_DIR]
import { join } from 'node:path';
import { appendFileSync, existsSync, readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { validateEntryFile } from '../validate-entry.mjs';

export const PINS = {
  eval_modes_sha256: 'cfa4b7e8f206088fcce4ee139dbd4710cb3abbded6f9c7abf60e33fe00f3c768',
  source_commit: '3a050e6bb3ae61359bb1ac2deee9f427680c1c94',
  model_sha256: 'ee6a740cbee293407e190af06008bd0c10d110d7fd3d5f8c7ab343a09e1d7381',
  cohort_sha256: '018364de827b5406b626bfbb8c526dd71822ae3a93b2bd86bf3f63258c46797c',
  inventory_sha256: 'bcc324d34ac1aa13009ad79e97940f384df32d84b876b7c7e837603918414bf1',
};
export const ENVIRONMENT = { control: '', terminal_t1: 'DRE_DIAG_TERMINAL_TEMPERATURE=1', all_t1: 'DRE_DIAG_DECODING_TEMPERATURE=1' };
export const COHORT_HASHES = ['505562ce3f89e69932e1ed16dc82e36d7d5b554830227e41e23b8ac9fb2af6d4', 'b71938a7cf595afdd35bcb7e89d24a7bcce3700c0011b1de81ecc94d97b6c46d',
  '280ebf26119f5e8909110fe13b07a404e239444286b9d6fe92074ac02701d4ae', '1b9c9ffaec698b230d103546ebf05a261805aaa70c4567232653bc83fb086363',
  '76105462a29121ba2def07c638b2e6ae2b1073af49563c049eb8dc78b17976e8', '7659394f2eed1f0c6719610db94f9ec56975921264efee0bac8118430123b0ac',
  '3e67fbb404fcba43625f0706cee924451a732c7f405b142be103659f7c387d4c', '05a12d51efc280e3e71be5629e75055f7b2c373e55038d80cf3e944f6576b60d',
  'ce95cf67117c54d03b6c5601eb7c87e35e3eec8c275161a6c23a0923df219f6c', '88cc8bb0cf6daea5b8f443691fc3ac6ee1b0d7ad682f2a62d7530abbe9ee4992',
  'd5eed01e5006457b0fff9c4f490a4fda7cb6e750b5d9038b0c5581326f9eb670', '74aea5fdb2bdfd643d7424dd2a0ecfa417c30659606c9493f80cf39566ff8caf',
  '00532d5bda4fc6e2b0a9480edce8e8deff0c19233f47d30f941102c97b664ca2', 'eaa6586494726c0cd79541adbbb49f32bc00b0d15de4dc1892d34c2b1dea839b',
  '8d836ace86c12e4f0bae8381adf1970bee4d5e706cbbc42c7ec685202ba42d37', 'fc9da55d56c2df131f25ef304424f08bb12c4a0c3980168d21cbf748c8c0cdf4',
  '0a30f1a561d1cb8738b806420fc8ced214cfd8560ce4f72b6b740c78df49cbd0', '3c95bf65712cb900909f3c64a661d1325bf963c632263aa269808d8912e9045f',
  'a066b8e5f9aadffe696b942fb2864f44de966fe2047eb1f24db0e23266b1b416', 'a47b44b11c673f72318c79ef895c32732d64e9f5431019dc126449b6addbc20a'];
// Tartu, Carey Business School, Ocean Waves (film), Siberia Governorate, Carl Dix, Raimundo Fernandez-Villaverde.
export const EARLIER = new Set([0, 1, 2, 4, 7, 15].map(i => COHORT_HASHES[i]));
export const A_PINS = { 'report.json': 'dbf87cdede13809c1c7e9b5bb32d25f70b39b4d4f524fae0309496b28bdc1826',
  'eval.err': '0eeaf4651c4a071c13849c6835d7f70fb3c30a0fad406ad47c57ffddebaa9129', binary: 'bfc2829d90f133758f24b58d981b996eeac963afcd6e323f12c9762a888812cd' };
const NO_RELATION = 0, ANSWER = 0.5, COLLAPSED = 0.999, LAW_TOLERANCE = 1e-4, MIN_SLOTS = 10, AGREEMENT = 0.9, CLAMP = 1e-7;

const sha = path => createHash('sha256').update(readFileSync(path)).digest('hex');
const json = path => existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')) : null;
const logit = p => { const q = Math.min(Math.max(p, CLAMP), 1 - CLAMP); return Math.log(q / (1 - q)); };
const quantiles = xs => { if (!xs.length) return null; const s = [...xs].sort((a, b) => a - b); const at = f => s[Math.round(f * (s.length - 1))];
  return { n: s.length, q25: at(0.25), median: at(0.5), q75: at(0.75) }; };

// Per document of one setting's eval.err: terminal slots, opening lines, readout lines.
export function parseLog(text) {
  const documents = new Map(); let buffer = [];
  for (const line of text.split('\n')) {
    if (!line.startsWith('{')) continue;
    let o; try { o = JSON.parse(line); } catch { continue; }
    if (o.kind === 'terminal_slot' || o.kind === 'extract_opening') buffer.push(o);
    else if (o.kind === 'extract_readout') {
      if (!documents.has(o.document)) documents.set(o.document, { slots: [], openings: [], readouts: [] });
      const d = documents.get(o.document);
      for (const b of buffer) (b.kind === 'terminal_slot' ? d.slots : d.openings).push(b);
      buffer = []; d.readouts.push(o);
    }
  }
  return documents;
}

// Rows' stop calls and whether each stopped at a joint stop.
export function stops(openings) {
  const byCall = new Map();
  for (const o of openings) { if (!byCall.has(o.call)) byCall.set(o.call, []); byCall.get(o.call).push(o); }
  const rows = new Map();
  for (const o of openings) if (o.terminal && !rows.has(o.trajectory)) rows.set(o.trajectory, o.call);
  return new Map([...rows].map(([row, call]) => [row, { call, joint: byCall.get(call).every(x => x.terminal) }]));
}

export function predicted(slot) {
  const g = 1 / slot.temperature, e = slot.unit.p_no_relation;
  const above = slot.unit.above_1pct.reduce((s, [, p]) => s + p ** g, 0);
  return { value: e ** g / (e ** g + above), below_bound: slot.unit.mass_below_1pct * 0.01 ** (g - 1) };
}

function load(dir, setting) {
  const provenance = json(join(dir, 'provenance.json')), run = json(join(dir, 'run.json')), report = json(join(dir, 'report.json'));
  const problems = [];
  if (!provenance || !run || !report) problems.push(`${setting}: missing provenance, run or report`);
  else {
    if (run.exit !== 0 || run.timed_out) problems.push(`${setting}: exit ${run.exit}${run.timed_out ? ' (timed out)' : ''}`);
    for (const [key, value] of Object.entries(PINS)) if (provenance[key] !== value) problems.push(`${setting}: ${key} ${provenance[key]} differs from ${value}`);
    if (provenance.setting !== setting || provenance.environment !== ENVIRONMENT[setting]) problems.push(`${setting}: setting or environment differs`);
  }
  const documents = report?.modes?.proposed_entities?.documents ?? [];
  const hashes = documents.map(d => d.record_sha256);
  if (report && (hashes.length !== 20 || new Set(hashes).size !== 20 || hashes.some(h => !COHORT_HASHES.includes(h)))) problems.push(`${setting}: documents are not the 20 cohort records`);
  const log = existsSync(join(dir, 'eval.err')) ? parseLog(readFileSync(join(dir, 'eval.err'), 'utf8')) : new Map();
  const rows = documents.map(d => {
    const steps = d.diffusion?.steps ?? [];
    return { id: d.id, hash: d.record_sha256, calls: steps.length ? steps[steps.length - 1].step : null, termination: d.diffusion?.termination ?? null,
      first: steps[0]?.counts ?? null, last: steps[steps.length - 1]?.counts ?? null, log: log.get(d.id) ?? { slots: [], openings: [], readouts: [] } };
  });
  return { setting, provenance, run, rows, problems, budget: json(join(dir, 'budget-line.json')), locks: json(join(dir, 'locks.json')) };
}

function drawn(slots) { return slots.filter(s => s.draw.relation !== NO_RELATION).length; }
function pooledLegal(log) { const last = log.readouts[log.readouts.length - 1]; return last ? last.pooled.filter(p => p[4]).length : 0; }
function emitted(log) { const last = log.readouts[log.readouts.length - 1]; return last ? last.pooled.filter(p => p[5]).length : 0; }

function collapse(rows) {
  const slots = rows.flatMap(r => r.log.slots.map(s => ({ ...s, document: r.id })));
  const answer = slots.filter(s => s.unit.p_no_relation < ANSWER);
  const collapsed = answer.filter(s => s.p_no_relation >= COLLAPSED);
  const pairs = answer.map(s => { const p = predicted(s); return { document: s.document, observed: s.p_no_relation, predicted: p.value, below_bound: p.below_bound,
    agree: (p.value >= ANSWER) === (s.p_no_relation >= ANSWER), excess: logit(s.p_no_relation) - logit(p.value),
    clamped: [s.p_no_relation, p.value].some(v => v <= CLAMP || v >= 1 - CLAMP) }; });
  const perDocument = {};
  for (const r of rows) { const mine = pairs.filter(p => p.document === r.id); if (mine.length) perDocument[r.id] = { slots: mine.length, excess: quantiles(mine.map(p => p.excess)) }; }
  return { terminal_slots: slots.length, answer_slots: answer.length, collapsed: collapsed.length, collapsed_share: answer.length ? collapsed.length / answer.length : null,
    agreement: pairs.length ? pairs.filter(p => p.agree).length / pairs.length : null, excess: quantiles(pairs.map(p => p.excess)),
    clamped: pairs.filter(p => p.clamped).length, largest_below_bound: Math.max(0, ...pairs.map(p => p.below_bound)), per_document: perDocument };
}

export function decide(control, treatment, extra = null) {
  const problems = [...control.problems, ...treatment.problems];
  // V3: control's logging.
  for (const r of control.rows) for (const s of r.log.slots) {
    if (Math.abs(s.temperature - 0.1) > 1e-6 || !s.unit || !Array.isArray(s.unit.above_1pct)) { problems.push(`V3: ${r.id} control slot without gamma 0.1 or the unit law`); break; }
  }
  // V1, V2: terminal_t1 equals control up to the stopping call; its terminal law is control's temperature-1 law.
  const validity = [];
  for (const c of control.rows) {
    const t = treatment.rows.find(x => x.hash === c.hash);
    if (!t) { problems.push(`V1: ${c.id} missing in terminal_t1`); continue; }
    const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
    const lastCall = Math.max(...c.log.readouts.map(x => x.call));
    const v1 = same(c.log.openings, t.log.openings) && same(c.log.readouts.filter(x => x.call < lastCall), t.log.readouts.filter(x => x.call < lastCall));
    const cStops = stops(c.log.openings);
    let v2 = true, jointSlots = 0;
    for (const [row, stop] of cStops) {
      if (!stop.joint) continue;
      const cs = c.log.slots.filter(s => s.row === row), ts = t.log.slots.filter(s => s.row === row);
      if (cs.length !== ts.length) { v2 = false; continue; }
      for (const s of ts) {
        const k = cs.find(x => x.slot === s.slot); jointSlots++;
        if (!k || Math.abs(s.temperature - 1) > 1e-6 || Math.abs(s.p_no_relation - k.unit.p_no_relation) > LAW_TOLERANCE) v2 = false;
      }
    }
    validity.push({ document: c.id, v1, v2, joint_slots: jointSlots });
    if (!v1) problems.push(`V1: ${c.id} states differ before the stopping call`);
    if (!v2) problems.push(`V2: ${c.id} terminal_t1 law differs from control's temperature-1 law (tolerance ${LAW_TOLERANCE}) or is not at temperature 1`);
  }
  const fresh = control.rows.filter(r => !EARLIER.has(r.hash)), earlier = control.rows.filter(r => EARLIER.has(r.hash));
  const r1r4 = collapse(fresh), reproductionReadings = collapse(earlier);
  if (r1r4.answer_slots < MIN_SLOTS) problems.push(`fewer than ${MIN_SLOTS} answer slots on the 14 fresh documents (${r1r4.answer_slots})`);
  const R1 = r1r4.answer_slots >= MIN_SLOTS && r1r4.collapsed_share > ANSWER;
  const R4 = r1r4.agreement != null && r1r4.agreement > AGREEMENT;
  // R2 on joint-stop rows.
  const perDocument = control.rows.map(c => {
    const t = treatment.rows.find(x => x.hash === c.hash) ?? { log: { slots: [], openings: [], readouts: [] } };
    const joint = [...stops(c.log.openings)].filter(([, s]) => s.joint).map(([row]) => row);
    const off = [...stops(c.log.openings)].filter(([, s]) => !s.joint).map(([row]) => row);
    const pick = (log, rows) => log.slots.filter(s => rows.includes(s.row));
    const tPool = pooledLegal(t.log), tEmit = emitted(t.log);
    return { document: c.id, joint_rows: joint, off_joint_rows: off,
      control: { drawn: drawn(pick(c.log, joint)), pooled_legal: pooledLegal(c.log), emitted: emitted(c.log), first: c.first, last: c.last, calls: c.calls, termination: c.termination },
      terminal_t1: { drawn: drawn(pick(t.log, joint)), pooled_legal: tPool, emitted: tEmit, first: t.first ?? null, last: t.last ?? null, calls: t.calls ?? null, termination: t.termination ?? null,
        readout_drops_drawn_facts: tPool > 0 && tEmit === 0 } };
  });
  const sum = (setting, key) => perDocument.reduce((s, d) => s + d[setting][key], 0);
  const R2 = sum('terminal_t1', 'drawn') > sum('control', 'drawn') && sum('terminal_t1', 'pooled_legal') > sum('control', 'pooled_legal');
  const verdict = problems.length ? 'NOT_MEASURED' : !(R1 && R2) ? 'KILLED' : R4 ? 'SURVIVES' : 'SURVIVES_BEYOND_SINGLE_FACTOR';
  const treatment2 = extra ? extra.rows.map(r => ({ document: r.id, calls: r.calls, termination: r.termination, first: r.first, last: r.last,
    terminal_slots: r.log.slots.length, drawn: drawn(r.log.slots), pooled_legal: pooledLegal(r.log), emitted: emitted(r.log) })) : null;
  return { verdict, problems, validity,
    R1: { holds: R1, ...r1r4, documents: fresh.length }, R2: { holds: R2, drawn: { control: sum('control', 'drawn'), terminal_t1: sum('terminal_t1', 'drawn') },
      pooled_legal: { control: sum('control', 'pooled_legal'), terminal_t1: sum('terminal_t1', 'pooled_legal') },
      emitted: { control: sum('control', 'emitted'), terminal_t1: sum('terminal_t1', 'emitted') }, per_document: perDocument },
    R4: { holds: R4, agreement: r1r4.agreement, excess: r1r4.excess, per_document: r1r4.per_document, clamped: r1r4.clamped },
    earlier_six_reported: reproductionReadings, treatment_2: treatment2, extra_problems: extra?.problems ?? null };
}

function reproduction(aDir, control) {
  const files = Object.fromEntries(['report.json', 'eval.err'].map(name => [name, sha(join(aDir, name))]));
  if (files['report.json'] !== A_PINS['report.json'] || files['eval.err'] !== A_PINS['eval.err']) return { checked: false, reason: 'setting A files differ from their pinned hashes', files };
  const a = parseLog(readFileSync(join(aDir, 'eval.err'), 'utf8'));
  const strip = s => { const { unit, ...rest } = s; const { above_1pct, mass_below_1pct, ...u } = unit ?? {}; return { ...rest, unit: u }; };
  const documents = [...a.keys()].map(id => {
    const c = control.rows.find(r => r.id === id)?.log;
    if (!c) return { document: id, present: false };
    const same = (x, y) => JSON.stringify(x) === JSON.stringify(y);
    return { document: id, openings_equal: same(a.get(id).openings, c.openings), readouts_equal: same(a.get(id).readouts, c.readouts),
      terminal_slots_equal_on_a_fields: same(a.get(id).slots, c.slots.map(strip)) };
  });
  return { checked: true, byte_for_byte: false, why_not_byte_for_byte: 'A ran eval_modes-diag bfc2829d (without the 400f9a8f logging) on six documents; the control runs cfa4b7e8 on all 20, so its files differ by construction; the comparison is per document and per line on the fields A logged',
    files, binary: A_PINS.binary, documents };
}

if (import.meta.main) {
  const args = Bun.argv.slice(2);
  const [entryPath, out] = args; const at = args.indexOf('--reproduction'); const aDir = at >= 0 ? args[at + 1] : null;
  if (!entryPath || !out) throw new Error('usage: report.mjs ENTRY OUT_DIR [--reproduction A_DIR]');
  const root = process.env.DRE_EXPERIMENTS_ROOT;
  if (!root) throw new Error('DRE_EXPERIMENTS_ROOT names the budget.jsonl the runs are recorded in');
  const { entry, commit } = await validateEntryFile(entryPath);
  const [control, treatment, extra] = ['control', 'terminal_t1', 'all_t1'].map(s => load(join(out, s), s));
  const decision = decide(control, treatment, extra);
  const budget = join(root, 'budget.jsonl');
  for (const setting of [control, treatment, extra]) if (setting.budget) {
    const text = JSON.stringify(setting.budget);
    if (!(existsSync(budget) && readFileSync(budget, 'utf8').split('\n').includes(text))) appendFileSync(budget, `${text}\n`);
  }
  const result = { id: entry.id, test_index: 0, tier: 2, entry_commit: commit, ...decision,
    reproduction: aDir ? reproduction(aDir, control) : null,
    records: Object.fromEntries([control, treatment, extra].map(s => [s.setting, { provenance: s.provenance, run: s.run, locks: s.locks, budget_line: s.budget }])),
    budget: budget, decided_at: new Date().toISOString() };
  console.error(`H106: ${result.verdict}; R1 ${decision.R1.holds} (answer ${decision.R1.answer_slots}, collapsed ${decision.R1.collapsed}); R2 ${decision.R2.holds} (drawn ${decision.R2.drawn.control} -> ${decision.R2.drawn.terminal_t1}, pooled legal ${decision.R2.pooled_legal.control} -> ${decision.R2.pooled_legal.terminal_t1}, emitted ${decision.R2.emitted.control} -> ${decision.R2.emitted.terminal_t1}); R4 ${decision.R4.holds} (agreement ${decision.R4.agreement}, excess ${JSON.stringify(decision.R4.excess)})${decision.problems.length ? `; problems: ${decision.problems.join('; ')}` : ''}`);
  console.log(JSON.stringify(result));
}
