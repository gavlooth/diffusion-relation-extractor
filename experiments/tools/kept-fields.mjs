// H165/H167 component signal: the fields a decoding trace revealed on ordinary calls, how many of
// them were right, and how many were revealed on the last call.
//
// A revealed field set is one slot's fields revealed on one call. It is right together when the
// slot's held values after the call (the values it held before plus every field
// revealed on the call) agree together with one labelled fact. The field share counts each revealed
// field by its set's verdict. A revealed EMPTY relation closes its slot and is counted apart, as
// an exclusion from both shares. The script reads the `reveal_call` lines of the current trace:
// `offered`, `kept`, `deferred`, `selected`, `kept_slots`, `last`, `added_nothing`. A trace from
// before H167 writes `due` where this one writes `offered`.
//
// Beside the shares: kept sets by number of fields and how many of each size are right together,
// the kept sets of two or more fields that are not right together but have a right part (the held
// values before the call with a nonempty proper subset of the kept fields agree with one labelled
// fact), the sets of an empty slot that keep all five fields on one call and how many of them are
// right together, calls per trajectory, and the kept sets right and wrong together per document
// and per trajectory (for a bootstrap over trajectories).
//
// The reference must hold labelled relations as the canonical relation names the trace's labels
// map to: build it with kept-fields-reference.mjs. A reference that names relations by their raw
// dataset ids (the one used from H166 to H168, redocred:P131 where the trace holds wikidata:P131)
// matches almost no kept relation and gives shares far too low (corrected 2026-12-09, H169).
//
// Usage: bun experiments/tools/kept-fields.mjs TRACE_LOG REFERENCE_JSON RELATIONS_JSON LABELS_JSON
//   TRACE_LOG       stderr of eval_modes under DRE_COMPONENT_PROFILE=1 (`reveal_call` lines)
//   REFERENCE_JSON  [{id, gold: [[subject, object, relation name]], names: {entity: [[start, end]]}}]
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

const ordinary = { calls: 0, offered: 0, deferred: 0, kept: 0, calls_keeping_nothing: 0, calls_adding_nothing: 0,
  sets: 0, sets_right: 0, sets_wrong: 0, sets_wrong_with_a_right_part: 0, sets_empty: 0, fields_right: 0, fields_wrong: 0, fields_empty: 0 };
const setSizes = {};
const setSizesRight = {};
const fiveFields = { sets: 0, right: 0 };
const last = { calls: 0, offered: 0, kept: 0 };
const trajectories = new Set();
// Ordinary-call kept sets right and wrong together (EMPTY excluded), per trajectory and per document.
const byTrajectory = new Map();
const byDocument = new Map();
const tally = (map, key) => { if (!map.has(key)) map.set(key, { right: 0, wrong: 0 }); return map.get(key); };
for await (const line of createInterface({ input: createReadStream(trace), crlfDelay: Infinity })) {
  if (!line.includes('"kind":"reveal_call"')) continue;
  const call = JSON.parse(line);
  trajectories.add(`${call.document}\u0000${call.trajectory}`);
  if (call.last) {
    last.calls++; last.offered += call.offered; last.kept += call.kept;
    continue;
  }
  const document = documents.get(call.document);
  if (!document) throw Error(`no reference for ${call.document}`);
  ordinary.calls++; ordinary.offered += call.offered; ordinary.deferred += call.deferred; ordinary.kept += call.kept;
  ordinary.calls_adding_nothing += Number(call.added_nothing);
  if (call.kept === 0) ordinary.calls_keeping_nothing++;
  const keptIn = new Map();
  for (const [slot, field] of call.selected) keptIn.set(slot, [...keptIn.get(slot) ?? [], field]);
  let counted = 0;
  for (const slot of call.kept_slots) {
    const fields = keptIn.get(slot.slot) ?? [], kept = fields.length;
    counted += kept;
    if (kept === 0) continue;
    setSizes[kept] = (setSizes[kept] ?? 0) + 1;
    ordinary.sets++;
    const name = labels[slot.relation];
    if (name === 'NO_RELATION') { ordinary.sets_empty++; ordinary.fields_empty += kept; continue; }
    const right = agrees(document, canonical[name] ?? name, slot.bytes, slot.held);
    if (right) { ordinary.sets_right++; ordinary.fields_right += kept; setSizesRight[kept] = (setSizesRight[kept] ?? 0) + 1; }
    else {
      ordinary.sets_wrong++; ordinary.fields_wrong += kept;
      const before = slot.held.map((held, field) => held && !fields.includes(field));
      const partRight = Array.from({ length: (1 << kept) - 2 }, (_, index) => index + 1).some(mask =>
        agrees(document, canonical[name] ?? name, slot.bytes, before.map((held, field) =>
          held || fields.some((keptField, at) => keptField === field && mask >> at & 1))));
      ordinary.sets_wrong_with_a_right_part += Number(partRight);
    }
    for (const counts of [tally(byTrajectory, `${call.document}\u0000${call.trajectory}`), tally(byDocument, call.document)]) counts[right ? 'right' : 'wrong']++;
    // Five fields kept on one call: the slot held nothing before it.
    if (kept === 5) { fiveFields.sets++; fiveFields.right += Number(right); }
  }
  if (counted !== call.selected.length) throw Error(`call ${call.call} of ${call.document}: ${counted} revealed fields in slots against ${call.selected.length}`);
}
const share = (part, whole) => whole ? part / whole : null;
console.log(JSON.stringify({
  trajectories: trajectories.size,
  ordinary: { ...ordinary,
    kept_share_of_offered: share(ordinary.kept, ordinary.offered),
    set_sizes: setSizes,
    set_sizes_right_together: setSizesRight,
    five_field_sets: { ...fiveFields, right_share: share(fiveFields.right, fiveFields.sets) },
    sets_jointly_right_share: share(ordinary.sets_right, ordinary.sets_right + ordinary.sets_wrong),
    fields_right_share: share(ordinary.fields_right, ordinary.fields_right + ordinary.fields_wrong) },
  last,
  revealed_on_last_call_share: share(last.kept, ordinary.kept + last.kept),
  calls_per_trajectory: share(ordinary.calls + last.calls, trajectories.size),
  by_document: Object.fromEntries(byDocument),
  by_trajectory: [...trajectories].map(key => { const [document, trajectory] = key.split('\u0000');
    return { document, trajectory: Number(trajectory), ...(byTrajectory.get(key) ?? { right: 0, wrong: 0 }) }; }),
}, null, 1));
