// Shared by the reveal-trace readers (kept-fields.mjs, held-fit.mjs, last-call-facts.mjs): the
// scorer reference, the masked alias matching of a slot's values against the labelled facts, and the
// `reveal_call` lines of an eval_modes trace.
//
// REFERENCE_JSON  [{id, gold: [[subject, object, relation name]], names: {entity: [[start, end]]}}]
// RELATIONS_JSON  label name -> canonical relation name
// LABELS_JSON     label index -> label name
import { createReadStream, readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';

export function loadReference(referencePath, relationsPath, labelsPath) {
  const documents = new Map(JSON.parse(readFileSync(referencePath, 'utf8')).map(document => [document.id, document]));
  const canonical = JSON.parse(readFileSync(relationsPath, 'utf8'));
  const labels = JSON.parse(readFileSync(labelsPath, 'utf8'));
  // The canonical relation name of a trace's label index (the raw name when it has none).
  const relationName = relation => canonical[labels[relation]] ?? labels[relation];
  return { documents, canonical, labels, relationName };
}

const sideAgrees = (mentions, start, end, hasStart, hasEnd) => !hasStart && !hasEnd ||
  mentions.some(([a, b]) => (!hasStart || a === start) && (!hasEnd || b === end));

// Whether the held fields of a slot (relation name, endpoint bytes [subject start, subject end,
// object start, object end]) agree together with one labelled fact under any of its aliases. A
// field that is not held constrains nothing; with every field held this is an exact match.
export const agrees = (document, relation, bytes, held) => document.gold.some(([subject, object, predicate]) =>
  (!held[0] || relation === predicate) &&
  sideAgrees(document.names[subject], bytes[0], bytes[1], held[1], held[2]) &&
  sideAgrees(document.names[object], bytes[2], bytes[3], held[3], held[4]));

export const ALL_HELD = [true, true, true, true, true];

// The parsed `reveal_call` lines of a trace, in order.
export async function* revealCalls(trace) {
  for await (const line of createInterface({ input: createReadStream(trace), crlfDelay: Infinity })) {
    if (line.includes('"kind":"reveal_call"')) yield JSON.parse(line);
  }
}
