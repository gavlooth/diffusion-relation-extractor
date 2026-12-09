// H165/H166 component signal: the fields a decoding trace revealed on ordinary calls, how many of
// them were right, and how many were revealed on the last call.
//
// A revealed field set is one slot's fields revealed on one call. It is right under the joint
// label when the slot's held values after the call (the values it held before plus every field
// revealed on the call) agree together with one labelled fact. The field share counts each revealed
// field by its set's verdict. A revealed EMPTY relation closes its slot and is counted apart, as
// an exclusion from both shares. The same script reads the H165 and H166 traces (the lines of
// `reveal_call` that both write: `due`, `kept`, `deferred`, `selected`, `kept_slots`, `last`); the
// skipped-for-EMPTY counts exist only in the H166 trace.
//
// Usage: bun experiments/tools/kept-fields.mjs TRACE_LOG REFERENCE_JSON RELATIONS_JSON LABELS_JSON
//   TRACE_LOG       stderr of eval_modes under DRE_COMPONENT_PROFILE=1 (`reveal_call` lines)
//   REFERENCE_JSON  [{id, gold: [[subject, object, relation]], names: {entity: [[start, end]]}}]
//   RELATIONS_JSON  label name -> canonical relation name
//   LABELS_JSON     label index -> label name
import { createReadStream, readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';

const [trace, referencePath, relationsPath, labelsPath] = process.argv.slice(2);
if (!labelsPath) throw Error('usage: kept-fields.mjs TRACE_LOG REFERENCE_JSON RELATIONS_JSON LABELS_JSON');
const documents = new Map(JSON.parse(readFileSync(referencePath, 'utf8')).map(document => [document.id, document]));
const canonical = JSON.parse(readFileSync(relationsPath, 'utf8'));
const labels = JSON.parse(readFileSync(labelsPath, 'utf8'));

const sideAgrees = (mentions, start, end, hasStart, hasEnd) => !hasStart && !hasEnd ||
  mentions.some(([a, b]) => (!hasStart || a === start) && (!hasEnd || b === end));
const agrees = (document, relation, bytes, held) => document.gold.some(([subject, object, predicate]) =>
  (!held[0] || relation === predicate) &&
  sideAgrees(document.names[subject], bytes[0], bytes[1], held[1], held[2]) &&
  sideAgrees(document.names[object], bytes[2], bytes[3], held[3], held[4]));

const ordinary = { calls: 0, due: 0, deferred: 0, kept: 0, calls_keeping_nothing: 0,
  sets: 0, sets_right: 0, sets_wrong: 0, sets_empty: 0, fields_right: 0, fields_wrong: 0, fields_empty: 0,
  empty_skipped_endpoints: 0, empty_skipped_relations: 0, skipped_counts_in_trace: false };
const setSizes = {};
const last = { calls: 0, due: 0, kept: 0 };
const trajectories = new Set();
for await (const line of createInterface({ input: createReadStream(trace), crlfDelay: Infinity })) {
  if (!line.includes('"kind":"reveal_call"')) continue;
  const call = JSON.parse(line);
  trajectories.add(`${call.document}\u0000${call.trajectory}`);
  if (call.last) {
    last.calls++; last.due += call.due; last.kept += call.kept;
    continue;
  }
  const document = documents.get(call.document);
  if (!document) throw Error(`no reference for ${call.document}`);
  ordinary.calls++; ordinary.due += call.due; ordinary.deferred += call.deferred; ordinary.kept += call.kept;
  if (call.empty_skipped_endpoints !== undefined) {
    ordinary.skipped_counts_in_trace = true;
    ordinary.empty_skipped_endpoints += call.empty_skipped_endpoints;
    ordinary.empty_skipped_relations += call.empty_skipped_relations;
  }
  if (call.kept === 0) ordinary.calls_keeping_nothing++;
  const keptIn = new Map();
  for (const [slot] of call.selected) keptIn.set(slot, (keptIn.get(slot) ?? 0) + 1);
  let counted = 0;
  for (const slot of call.kept_slots) {
    const kept = keptIn.get(slot.slot) ?? 0;
    counted += kept;
    if (kept === 0) continue;
    setSizes[kept] = (setSizes[kept] ?? 0) + 1;
    ordinary.sets++;
    const name = labels[slot.relation];
    if (name === 'NO_RELATION') { ordinary.sets_empty++; ordinary.fields_empty += kept; continue; }
    if (agrees(document, canonical[name] ?? name, slot.bytes, slot.held)) { ordinary.sets_right++; ordinary.fields_right += kept; }
    else { ordinary.sets_wrong++; ordinary.fields_wrong += kept; }
  }
  if (counted !== call.selected.length) throw Error(`call ${call.call} of ${call.document}: ${counted} revealed fields in slots against ${call.selected.length}`);
}
const share = (part, whole) => whole ? part / whole : null;
console.log(JSON.stringify({
  trajectories: trajectories.size,
  ordinary: { ...ordinary,
    revealed_share_of_due: share(ordinary.kept, ordinary.due),
    set_sizes: setSizes,
    sets_jointly_right_share: share(ordinary.sets_right, ordinary.sets_right + ordinary.sets_wrong),
    fields_right_share: share(ordinary.fields_right, ordinary.fields_right + ordinary.fields_wrong) },
  last,
  revealed_on_last_call_share: share(last.kept, ordinary.kept + last.kept),
}, null, 1));
