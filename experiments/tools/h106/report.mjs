#!/usr/bin/env bun
// H106 tier 2 decision: the terminal EMPTY-collapse check over OUT_DIR/{control,terminal_t1,all_t1} (run.sh).
// Definitions (computable; thresholds from the entry):
//   documents      the 20 report-cohort records, identified by record hash (COHORT_HASHES). EARLIER are the six
//                  documents the stopped pre-registration attempt ran (setting A); FRESH are the other 14.
//   lines of a document: the `terminal_slot` and `extract_opening` lines before its `extract_readout` line
//                  (--max-padded-tokens 1: one document per batch).
//   row            a trajectory of a document: `extract_opening.trajectory`, and `terminal_slot.trajectory`
//                  (2d0f2c66 logging). Terminal slots are keyed by (document, trajectory, slot); their `row`
//                  (the chain row of the batch) is never used as a key.
//   terminal slot  P_dec = its decoding-law p_no_relation, P_1 = its temperature-1 unit.p_no_relation,
//                  gamma = its logged temperature.
//   stop call of a row: the call of the row's first `extract_opening` line with terminal = true. A row is a
//                  joint-stop row when every `extract_opening` line at its stop call has terminal = true (the
//                  switch's rule: every advancing row stops at that call); other rows are off-joint rows.
//   answer slot    P_1 < 1/2.  collapsed: P_dec >= 0.999.  drawn: draw.relation != NO_RELATION (index 0).
// Keying (control and terminal_t1; any failure is NOT_MEASURED): every terminal_slot line carries an integer
//   trajectory; that trajectory has a terminal extract_opening line in the document; no (trajectory, slot) and no
//   extract_opening (call, trajectory) appears twice. Reported beside it: per stopped row, the terminal slots
//   against the opening line's slots + newborns at the stop call.
// Validity (terminal_t1 against control; any failure is NOT_MEASURED):
//   V1 per document: every extract_opening line, and every extract_readout line before the document's last call,
//      equal as JSON values in both settings (the states up to the stopping call are the same);
//   V2 per document: every control joint-stop row has at least one terminal slot, terminal_t1 has the same
//      slots on that row, logs gamma = 1 on each, and |P_dec(terminal_t1) - P_1(control)| <= 1e-4 on each; a
//      document with a joint-stop row has joint_slots > 0;
//   V3 control logs gamma = 0.1 on every slot and the unit law with above_1pct on every slot.
// Readings:
//   R1 (control, FRESH documents, all rows): at least 10 answer slots, and over the FRESH documents with at least
//      one answer slot the mean of the per-document collapsed shares > 1/2. The pooled share and, per document,
//      the share of answer slots with P_dec >= 1/2 are reported beside it.
//   R2 (terminal_t1 against control, all 20 documents, joint-stop rows): drawn slots and pooled legal facts
//      (last readout's pooled list, legal = true) both strictly larger in terminal_t1, summed over documents.
//      Readout emission is reported beside it; a document whose terminal_t1 pool holds legal facts while it
//      emits none is recorded as "readout drops drawn facts". Not part of any verdict.
//   Marginal-power heuristic (reported only, no reading): P_mp = e^(1/gamma) / (e^(1/gamma) + sum over logged
//      relations above 1% of p^(1/gamma)), e = P_1, on control's FRESH answer slots, with the per-document and
//      pooled share of slots where P_mp and P_dec fall on the same side of 1/2 and the difference
//      logit(P_dec) - logit(P_mp) (clamped to [1e-7, 1 - 1e-7], clamped counted). It raises temperature-1
//      marginals, which already mix pi(r|z), the states and the branch messages, to 1/gamma; the circuit tempers
//      only the local relation potential, so the difference has no sign or attribution.
//   Treatment 2 (all_t1) and the EARLIER six documents' R1 quantities are reported, not decided on.
// Verdict precedence: NOT_MEASURED (a control or terminal_t1 run missing, exit != 0 or timed out; a pinned hash
// differs; the documents are not exactly the 20 cohort records; keying, V1, V2 or V3 fails; fewer than 10 FRESH
// answer slots) before KILLED (R1 or R2 fails) before SURVIVES (R1 and R2 hold).
// Setting A's files are read only with --reproduction DIR, after their pinned hashes match, to report whether the
// regenerated control reproduces them; no reading uses them.
// Usage: DRE_EXPERIMENTS_ROOT=DIR bun experiments/tools/h106/report.mjs ENTRY OUT_DIR [--reproduction A_DIR]
import { join } from 'node:path';
import { appendFileSync, existsSync, readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { validateEntryFile } from '../validate-entry.mjs';

export const PINS = {
  eval_modes_sha256: '99f09c73f1a55efc81b914a45de673057f5434c47d279584622257704ec8cd79',
  source_commit: '2d0f2c661e341abee3022a6c5226e3b0360bb83e',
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
const NO_RELATION = 0, ANSWER = 0.5, COLLAPSED = 0.999, LAW_TOLERANCE = 1e-4, MIN_SLOTS = 10, CLAMP = 1e-7;

const sha = path => createHash('sha256').update(readFileSync(path)).digest('hex');
const json = path => existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')) : null;
const logit = p => { const q = Math.min(Math.max(p, CLAMP), 1 - CLAMP); return Math.log(q / (1 - q)); };
const quantiles = xs => { if (!xs.length) return null; const s = [...xs].sort((a, b) => a - b); const at = f => s[Math.round(f * (s.length - 1))];
  return { n: s.length, q25: at(0.25), median: at(0.5), q75: at(0.75) }; };
const mean = xs => xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : null;
const EMPTY_LOG = { slots: [], openings: [], readouts: [] };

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

// Rows' stop calls and whether each stopped at a joint stop, keyed by trajectory.
export function stops(openings) {
  const byCall = new Map();
  for (const o of openings) { if (!byCall.has(o.call)) byCall.set(o.call, []); byCall.get(o.call).push(o); }
  const rows = new Map();
  for (const o of openings) if (o.terminal && !rows.has(o.trajectory)) rows.set(o.trajectory, { call: o.call, joint: byCall.get(o.call).every(x => x.terminal), slots: o.slots + o.newborns });
  return rows;
}

// A document's terminal slots keyed by (trajectory, slot), and what makes the key absent or ambiguous.
export function keyed(log) {
  const problems = new Set(), seen = new Set();
  for (const o of log.openings) { const key = `${o.call}:${o.trajectory}`; if (seen.has(key)) problems.add(`extract_opening (call ${o.call}, trajectory ${o.trajectory}) appears twice`); seen.add(key); }
  const stopped = stops(log.openings), rows = new Map();
  for (const s of log.slots) {
    if (!Number.isInteger(s.trajectory)) { problems.add('terminal_slot without a trajectory index'); continue; }
    if (!stopped.has(s.trajectory)) { problems.add(`terminal_slot names trajectory ${s.trajectory}, which has no terminal extract_opening`); continue; }
    if (!rows.has(s.trajectory)) rows.set(s.trajectory, new Map());
    const slots = rows.get(s.trajectory);
    if (slots.has(s.slot)) { problems.add(`terminal_slot (trajectory ${s.trajectory}, slot ${s.slot}) appears twice`); continue; }
    slots.set(s.slot, s);
  }
  const counts = [...stopped].map(([trajectory, stop]) => ({ trajectory, opening_slots: stop.slots, terminal_slots: rows.get(trajectory)?.size ?? 0 }));
  return { stopped, rows, problems: [...problems], count_mismatches: counts.filter(c => c.opening_slots !== c.terminal_slots) };
}
const slotsOf = (k, trajectories = null) => [...k.rows].filter(([t]) => !trajectories || trajectories.includes(t)).flatMap(([, m]) => [...m.values()]);

export function marginalPower(slot) {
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
    const steps = d.diffusion?.steps ?? [], l = log.get(d.id) ?? EMPTY_LOG, k = keyed(l);
    for (const p of k.problems) problems.push(`keying: ${setting} ${d.id}: ${p}`);
    return { id: d.id, hash: d.record_sha256, calls: steps.length ? steps[steps.length - 1].step : null, termination: d.diffusion?.termination ?? null,
      first: steps[0]?.counts ?? null, last: steps[steps.length - 1]?.counts ?? null, log: l, keyed: k };
  });
  return { setting, provenance, run, rows, problems, budget: json(join(dir, 'budget-line.json')), locks: json(join(dir, 'locks.json')) };
}

function drawn(slots) { return slots.filter(s => s.draw.relation !== NO_RELATION).length; }
function pooledLegal(log) { const last = log.readouts[log.readouts.length - 1]; return last ? last.pooled.filter(p => p[4]).length : 0; }
function emitted(log) { const last = log.readouts[log.readouts.length - 1]; return last ? last.pooled.filter(p => p[5]).length : 0; }

// R1's quantities per document and over documents, and the marginal-power heuristic (reported only).
function collapse(rows) {
  const perDocument = {}, heuristic = {}, pairs = [];
  for (const r of rows) {
    const answer = slotsOf(r.keyed).filter(s => s.unit.p_no_relation < ANSWER);
    if (!answer.length) continue;
    const collapsed = answer.filter(s => s.p_no_relation >= COLLAPSED).length;
    perDocument[r.id] = { answer_slots: answer.length, collapsed, collapsed_share: collapsed / answer.length,
      share_p_dec_at_least_half: answer.filter(s => s.p_no_relation >= ANSWER).length / answer.length };
    const mine = answer.map(s => { const m = marginalPower(s); return { observed: s.p_no_relation, heuristic: m.value, below_bound: m.below_bound,
      same_side: (m.value >= ANSWER) === (s.p_no_relation >= ANSWER), difference: logit(s.p_no_relation) - logit(m.value),
      clamped: [s.p_no_relation, m.value].some(v => v <= CLAMP || v >= 1 - CLAMP) }; });
    heuristic[r.id] = { slots: mine.length, same_side_share: mine.filter(p => p.same_side).length / mine.length, difference: quantiles(mine.map(p => p.difference)) };
    pairs.push(...mine);
  }
  const documents = Object.values(perDocument), answer = documents.reduce((s, d) => s + d.answer_slots, 0), collapsed = documents.reduce((s, d) => s + d.collapsed, 0);
  return {
    collapse: { answer_slots: answer, collapsed, documents_with_answer_slots: documents.length,
      mean_document_collapsed_share: mean(documents.map(d => d.collapsed_share)), pooled_collapsed_share: answer ? collapsed / answer : null,
      mean_document_share_p_dec_at_least_half: mean(documents.map(d => d.share_p_dec_at_least_half)), per_document: perDocument },
    heuristic: { note: 'marginal-power heuristic: temperature-1 marginals raised to 1/gamma; tempers pi(r|z) and the state mixture as the circuit does not, so the difference has no sign or attribution; no reading attached',
      mean_document_same_side_share: mean(Object.values(heuristic).map(d => d.same_side_share)),
      pooled_same_side_share: pairs.length ? pairs.filter(p => p.same_side).length / pairs.length : null,
      difference: quantiles(pairs.map(p => p.difference)), clamped: pairs.filter(p => p.clamped).length,
      largest_below_bound: Math.max(0, ...pairs.map(p => p.below_bound)), per_document: heuristic } };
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
    let v2 = true, jointSlots = 0; const jointRows = [];
    for (const [trajectory, stop] of c.keyed.stopped) {
      if (!stop.joint) continue;
      jointRows.push(trajectory);
      const cs = c.keyed.rows.get(trajectory) ?? new Map(), ts = t.keyed.rows.get(trajectory) ?? new Map();
      if (!cs.size || cs.size !== ts.size) { v2 = false; continue; }
      for (const [slot, s] of ts) {
        const k = cs.get(slot); jointSlots++;
        if (!k || Math.abs(s.temperature - 1) > 1e-6 || Math.abs(s.p_no_relation - k.unit.p_no_relation) > LAW_TOLERANCE) v2 = false;
      }
    }
    if (jointRows.length && !jointSlots) v2 = false;
    validity.push({ document: c.id, v1, v2, joint_rows: jointRows, joint_slots: jointSlots,
      count_mismatches: { control: c.keyed.count_mismatches, terminal_t1: t.keyed.count_mismatches } });
    if (!v1) problems.push(`V1: ${c.id} states differ before the stopping call`);
    if (!v2) problems.push(`V2: ${c.id} a joint-stop row has no terminal slots, different slots in terminal_t1, or a terminal_t1 law that differs from control's temperature-1 law (tolerance ${LAW_TOLERANCE}) or is not at temperature 1`);
  }
  const fresh = control.rows.filter(r => !EARLIER.has(r.hash)), earlier = control.rows.filter(r => EARLIER.has(r.hash));
  const freshReadings = collapse(fresh), earlierReadings = collapse(earlier), c1 = freshReadings.collapse;
  if (c1.answer_slots < MIN_SLOTS) problems.push(`fewer than ${MIN_SLOTS} answer slots on the 14 fresh documents (${c1.answer_slots})`);
  const R1 = c1.answer_slots >= MIN_SLOTS && c1.mean_document_collapsed_share > ANSWER;
  // R2 on joint-stop rows.
  const perDocument = control.rows.map(c => {
    const t = treatment.rows.find(x => x.hash === c.hash) ?? { log: EMPTY_LOG, keyed: keyed(EMPTY_LOG) };
    const joint = [...c.keyed.stopped].filter(([, s]) => s.joint).map(([trajectory]) => trajectory);
    const off = [...c.keyed.stopped].filter(([, s]) => !s.joint).map(([trajectory]) => trajectory);
    const tPool = pooledLegal(t.log), tEmit = emitted(t.log);
    return { document: c.id, joint_rows: joint, off_joint_rows: off,
      control: { drawn: drawn(slotsOf(c.keyed, joint)), pooled_legal: pooledLegal(c.log), emitted: emitted(c.log), first: c.first, last: c.last, calls: c.calls, termination: c.termination },
      terminal_t1: { drawn: drawn(slotsOf(t.keyed, joint)), pooled_legal: tPool, emitted: tEmit, first: t.first ?? null, last: t.last ?? null, calls: t.calls ?? null, termination: t.termination ?? null,
        readout_drops_drawn_facts: tPool > 0 && tEmit === 0 } };
  });
  const sum = (setting, key) => perDocument.reduce((s, d) => s + d[setting][key], 0);
  const R2 = sum('terminal_t1', 'drawn') > sum('control', 'drawn') && sum('terminal_t1', 'pooled_legal') > sum('control', 'pooled_legal');
  const verdict = problems.length ? 'NOT_MEASURED' : !(R1 && R2) ? 'KILLED' : 'SURVIVES';
  const treatment2 = extra ? extra.rows.map(r => ({ document: r.id, calls: r.calls, termination: r.termination, first: r.first, last: r.last,
    terminal_slots: slotsOf(r.keyed).length, drawn: drawn(slotsOf(r.keyed)), pooled_legal: pooledLegal(r.log), emitted: emitted(r.log) })) : null;
  return { verdict, problems, validity,
    R1: { holds: R1, decided_on: 'mean over FRESH documents with answer slots of the per-document collapsed share', documents: fresh.length, ...c1 },
    R2: { holds: R2, drawn: { control: sum('control', 'drawn'), terminal_t1: sum('terminal_t1', 'drawn') },
      pooled_legal: { control: sum('control', 'pooled_legal'), terminal_t1: sum('terminal_t1', 'pooled_legal') },
      emitted: { control: sum('control', 'emitted'), terminal_t1: sum('terminal_t1', 'emitted') }, per_document: perDocument },
    marginal_power_heuristic: freshReadings.heuristic,
    earlier_six_reported: { ...earlierReadings.collapse, marginal_power_heuristic: earlierReadings.heuristic },
    treatment_2: treatment2, extra_problems: extra?.problems ?? null };
}

function reproduction(aDir, control) {
  const files = Object.fromEntries(['report.json', 'eval.err'].map(name => [name, sha(join(aDir, name))]));
  if (files['report.json'] !== A_PINS['report.json'] || files['eval.err'] !== A_PINS['eval.err']) return { checked: false, reason: 'setting A files differ from their pinned hashes', files };
  const a = parseLog(readFileSync(join(aDir, 'eval.err'), 'utf8'));
  // A logged neither the trajectory nor the relations above 1% with their mass below.
  const strip = s => { const { unit, trajectory, ...rest } = s; const { above_1pct, mass_below_1pct, ...u } = unit ?? {}; return { ...rest, unit: u }; };
  const documents = [...a.keys()].map(id => {
    const c = control.rows.find(r => r.id === id)?.log;
    if (!c) return { document: id, present: false };
    const same = (x, y) => JSON.stringify(x) === JSON.stringify(y);
    return { document: id, openings_equal: same(a.get(id).openings, c.openings), readouts_equal: same(a.get(id).readouts, c.readouts),
      terminal_slots_equal_on_a_fields: same(a.get(id).slots, c.slots.map(strip)) };
  });
  return { checked: true, byte_for_byte: false, why_not_byte_for_byte: 'A ran eval_modes-diag bfc2829d (without the 400f9a8f and 2d0f2c66 logging) on six documents; the control runs the pinned binary on all 20, so its files differ by construction; the comparison is per document and per line on the fields A logged',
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
  const r1 = decision.R1, r2 = decision.R2, mp = decision.marginal_power_heuristic;
  const problems = decision.problems;
  console.error(`H106: ${result.verdict}; R1 ${r1.holds} (answer ${r1.answer_slots} on ${r1.documents_with_answer_slots} documents, mean document collapsed share ${r1.mean_document_collapsed_share}, pooled ${r1.pooled_collapsed_share}, mean document share P_dec >= 1/2 ${r1.mean_document_share_p_dec_at_least_half}); R2 ${r2.holds} (drawn ${r2.drawn.control} -> ${r2.drawn.terminal_t1}, pooled legal ${r2.pooled_legal.control} -> ${r2.pooled_legal.terminal_t1}, emitted ${r2.emitted.control} -> ${r2.emitted.terminal_t1}); marginal-power heuristic (reported only: same side ${mp.mean_document_same_side_share} per document, ${mp.pooled_same_side_share} pooled, difference ${JSON.stringify(mp.difference)})${problems.length ? `; ${problems.length} problems, first: ${problems[0]}` : ''}`);
  console.log(JSON.stringify(result));
}
