// H172: how often the keep network reads a slot whose held values fit no labelled fact, and what
// its reopened fields did, from the reveal_call lines of an eval_modes trace.
//
// Per trajectory the script follows each slot's held fields and their values: the circuit
// revision's `remasked` fields leave a slot at the start of a call, the `kept_slots` give the
// fields held after the call's keeps with the drawn relation and endpoint bytes, and the
// `reopened` fields (H172) leave at its end. A slot read is a slot holding a field at an ordinary
// call, after the call's revision and before its keeps (every such slot is read since H172). Its
// held values fit no fact when they agree together with no labelled fact (as kept-fields.mjs
// judges a kept set). A reopened field sat on values that fit no fact when its slot's values
// before the reopening agree with none; it came back different and right when the field is
// later kept with another value in a set that is right together.
//
// Usage: bun experiments/tools/held-fit.mjs TRACE_LOG REFERENCE_JSON RELATIONS_JSON LABELS_JSON
//   (the reference files of kept-fields.mjs)
import { createReadStream, readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';

const [trace, referencePath, relationsPath, labelsPath] = process.argv.slice(2);
if (!labelsPath) throw Error('usage: held-fit.mjs TRACE_LOG REFERENCE_JSON RELATIONS_JSON LABELS_JSON');
const documents = new Map(JSON.parse(readFileSync(referencePath, 'utf8')).map(document => [document.id, document]));
const canonical = JSON.parse(readFileSync(relationsPath, 'utf8'));
const labels = JSON.parse(readFileSync(labelsPath, 'utf8'));

const sideAgrees = (mentions, start, end, hasStart, hasEnd) => !hasStart && !hasEnd ||
  mentions.some(([a, b]) => (!hasStart || a === start) && (!hasEnd || b === end));
const agrees = (document, relation, bytes, held) => document.gold.some(([subject, object, predicate]) =>
  (!held[0] || relation === predicate) &&
  sideAgrees(document.names[subject], bytes[0], bytes[1], held[1], held[2]) &&
  sideAgrees(document.names[object], bytes[2], bytes[3], held[3], held[4]));
const fits = (document, slot) => {
  const name = labels[slot.relation];
  // A held EMPTY relation fits no fact (a closed slot is not a fact).
  if (slot.held[0] && name === 'NO_RELATION') return false;
  return agrees(document, canonical[name] ?? name, slot.bytes, slot.held);
};
const value = (slot, field) => field === 0 ? slot.relation : slot.bytes[field - 1];

const trajectories = new Map();
const reopened = { fields: 0, on_values_fitting_no_fact: 0, came_back: 0, came_back_different: 0, came_back_different_and_right: 0 };
for await (const line of createInterface({ input: createReadStream(trace), crlfDelay: Infinity })) {
  if (!line.includes('"kind":"reveal_call"')) continue;
  const call = JSON.parse(line);
  const document = documents.get(call.document);
  if (!document) throw Error(`no reference for ${call.document}`);
  const key = `${call.document}\u0000${call.trajectory}`;
  if (!trajectories.has(key)) trajectories.set(key, { document: call.document, trajectory: call.trajectory, slots: new Map(), pending: new Map(), reads: 0, fit_no_fact: 0 });
  const state = trajectories.get(key);
  for (const [slot, field] of call.remasked ?? []) state.slots.get(slot) && (state.slots.get(slot).held[field] = false);
  if (!call.last) {
    for (const slot of state.slots.values()) {
      if (!slot.held.some(Boolean)) continue;
      state.reads++;
      state.fit_no_fact += Number(!fits(document, slot));
    }
  }
  const selected = new Map();
  for (const [slot, field] of call.selected) selected.set(slot, [...selected.get(slot) ?? [], field]);
  for (const kept of call.kept_slots) {
    state.slots.set(kept.slot, { relation: kept.relation, bytes: kept.bytes, held: [...kept.held] });
    for (const field of selected.get(kept.slot) ?? []) {
      const at = `${kept.slot}:${field}`;
      if (!state.pending.has(at)) continue;
      reopened.came_back++;
      if (value(kept, field) !== state.pending.get(at)) {
        reopened.came_back_different++;
        reopened.came_back_different_and_right += Number(fits(document, kept));
      }
      state.pending.delete(at);
    }
  }
  const before = new Map((call.reopened_slots ?? []).map(slot => [slot.slot, slot]));
  for (const [slot, field] of call.reopened ?? []) {
    const values = before.get(slot);
    reopened.fields++;
    reopened.on_values_fitting_no_fact += Number(!fits(document, values));
    state.pending.set(`${slot}:${field}`, value(values, field));
    state.slots.get(slot) && (state.slots.get(slot).held[field] = false);
  }
}
const rows = [...trajectories.values()];
const reads = rows.reduce((sum, row) => sum + row.reads, 0), none = rows.reduce((sum, row) => sum + row.fit_no_fact, 0);
console.log(JSON.stringify({
  slot_reads: reads, held_values_fit_no_fact: none, share: reads ? none / reads : null, reopened,
  by_trajectory: rows.map(({ document, trajectory, reads, fit_no_fact }) => ({ document, trajectory, reads, fit_no_fact })),
}, null, 1));
