// Facts completed on the last call against facts completed on ordinary calls only, from an
// eval_modes reveal trace (reveal_call lines) and its pooled proposed tuples.
//
// Per trajectory the script follows each slot's values through the calls (kept_slots give a slot's
// drawn relation and endpoint bytes when it keeps a field; remasked and reopened fields leave it). A
// slot of the trajectory's final state that holds a fact (relation not EMPTY) was completed on the last
// call when at least one of its fields was kept there, else on ordinary calls only. Right means its
// full values agree with a labelled fact (as kept-fields.mjs judges a set). A pooled tuple comes only
// from last-call-completed slots when every final slot of the document holding the same relation and
// endpoints was completed on the last call.
//
// Usage: bun last-call-facts.mjs TRACE_LOG PROPOSED_TUPLES_JSON REFERENCE_JSON RELATIONS_JSON LABELS_JSON
import { readFileSync } from 'node:fs';
import { ALL_HELD, agrees, loadReference, revealCalls } from './trace-reference.mjs';

const [trace, tuplesPath, referencePath, relationsPath, labelsPath] = process.argv.slice(2);
if (!labelsPath) throw Error('usage: last-call-facts.mjs TRACE_LOG PROPOSED_TUPLES_JSON REFERENCE_JSON RELATIONS_JSON LABELS_JSON');
const { documents, canonical, labels, relationName } = loadReference(referencePath, relationsPath, labelsPath);
// A final fact is right when all its fields, both endpoints included, match one labelled fact.
const right = (document, relation, bytes) =>
  labels[relation] !== 'NO_RELATION' && agrees(document, relationName(relation), bytes, ALL_HELD);
const trajectories = new Map();
for await (const call of revealCalls(trace)) {
  const key = `${call.document}\u0000${call.trajectory}`;
  if (!trajectories.has(key)) trajectories.set(key, { document: call.document, slots: new Map(), ended: false });
  const state = trajectories.get(key);
  // Remasked and reopened fields leave before the call's keeps here (held-fit.mjs applies reopening
  // after them); only the final values and the call that completed a slot are judged below.
  for (const [slot, field] of [...call.remasked ?? [], ...call.reopened ?? []]) state.slots.get(slot) && (state.slots.get(slot).held[field] = false);
  for (const kept of call.kept_slots) {
    // A slot kept on the last call was completed there; the last call is the trajectory's final call.
    state.slots.set(kept.slot, { relation: kept.relation, bytes: kept.bytes, held: [...kept.held], last: Boolean(call.last) });
  }
  if (call.last) state.ended = true;
}
const groups = { last_call: { facts: 0, right: 0 }, ordinary_only: { facts: 0, right: 0 } };
const finalByDocument = new Map();
for (const state of trajectories.values()) {
  if (!state.ended) continue;
  const document = documents.get(state.document);
  for (const slot of state.slots.values()) {
    if (labels[slot.relation] === 'NO_RELATION') continue;
    const group = slot.last ? groups.last_call : groups.ordinary_only;
    const isRight = right(document, slot.relation, slot.bytes);
    group.facts++; group.right += Number(isRight);
    const key = `${relationName(slot.relation)}|${slot.bytes.join(',')}`;
    if (!finalByDocument.has(state.document)) finalByDocument.set(state.document, new Map());
    const seen = finalByDocument.get(state.document);
    seen.set(key, { lastOnly: (seen.get(key)?.lastOnly ?? true) && slot.last, raw: labels[slot.relation] });
  }
}
for (const group of Object.values(groups)) group.right_share = group.facts ? group.right / group.facts : null;
const pooled = { facts: 0, right: 0, last_call_only: 0, last_call_only_right: 0, other: 0, other_right: 0, unmatched: 0 };
const nameOf = predicate => canonical[predicate] ?? predicate;
for (const document of JSON.parse(readFileSync(tuplesPath, 'utf8')).documents) {
  const reference = documents.get(document.id);
  const seen = finalByDocument.get(document.id) ?? new Map();
  for (const tuple of document.tuples) {
    const bytes = [tuple.subject.start_byte, tuple.subject.end_byte, tuple.object.start_byte, tuple.object.end_byte];
    const relation = labels.indexOf(tuple.predicate_id);
    const isRight = right(reference, relation, bytes);
    const origin = seen.get(`${nameOf(tuple.predicate_id)}|${bytes.join(',')}`);
    pooled.facts++; pooled.right += Number(isRight);
    if (!origin) { pooled.unmatched++; continue; }
    if (origin.lastOnly) { pooled.last_call_only++; pooled.last_call_only_right += Number(isRight); }
    else { pooled.other++; pooled.other_right += Number(isRight); }
  }
}
console.log(JSON.stringify({ trajectories: [...trajectories.values()].filter(state => state.ended).length, final_slots: groups, pooled }, null, 1));
