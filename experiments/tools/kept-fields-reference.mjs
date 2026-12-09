// The reference files of the kept-fields scorer (kept-fields.mjs), built from a frozen cohort file and the
// bundle's config.json.
//
// The trace holds the model's canonical label (an index into `ontology.labels`), so a labelled relation is
// taken from the record's native label through the label_mapping of the record's output schema
// (`output_schemas[].label_mapping`, the schema whose id is the record's source; redocred:P131 is
// wikidata:P131) and named by the ontology's relation name, as the scorer names the trace's label. A
// native label without a mapping is an error. Entities that share a mention text are merged into one, so
// a slot that points at another mention of the same name agrees as the trainer's entity aliases do.
//
// Usage: bun experiments/tools/kept-fields-reference.mjs COHORT_JSON CONFIG_JSON OUT_DIR
//   COHORT_JSON  diffusion-step0-cohort-v1 file: source_file, source_sha256, records[].line_sha256
//   CONFIG_JSON  the bundle's config.json
//   OUT_DIR      receives reference.json, relations.json and labels.json (existing files are refused)
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

const [cohortPath, configPath, out] = process.argv.slice(2);
if (!out) throw Error('usage: kept-fields-reference.mjs COHORT_JSON CONFIG_JSON OUT_DIR');
const paths = ['reference.json', 'relations.json', 'labels.json'].map(name => `${out}/${name}`);
for (const path of paths) if (existsSync(path)) throw Error(`${path} exists`);
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const cohort = JSON.parse(readFileSync(cohortPath, 'utf8'));
const config = JSON.parse(readFileSync(configPath, 'utf8'));
const source = readFileSync(cohort.source_file);
if (sha256(source) !== cohort.source_sha256) throw Error(`${cohort.source_file} differs from the cohort's source_sha256`);
const wanted = new Set(cohort.records.map(record => record.line_sha256));
const names = Object.fromEntries(config.ontology.relations.map(relation => [relation.id, relation.name]));
const mappings = new Map(config.output_schemas.map(schema => [schema.id, schema.label_mapping]));

const documents = [];
let start = 0;
while (start < source.length) {
  let end = source.indexOf(10, start);
  if (end < 0) end = source.length;
  const line = source.subarray(start, end);
  start = end + 1;
  if (!line.length || !wanted.has(sha256(line))) continue;
  const record = JSON.parse(line.toString('utf8'));
  const mapping = mappings.get(record.source);
  if (!mapping) throw Error(`${record.id}: no output schema ${record.source}`);
  // Entities sharing a mention text are one entity, named by the earliest.
  const parent = record.entities.map(entity => entity.id);
  const find = id => { while (parent[id] !== id) { parent[id] = parent[parent[id]]; id = parent[id]; } return id; };
  const first = new Map();
  for (const entity of record.entities) for (const mention of entity.mentions) {
    if (first.has(mention.text)) parent[find(entity.id)] = find(first.get(mention.text));
    else first.set(mention.text, entity.id);
  }
  const spans = {};
  for (const entity of record.entities) (spans[find(entity.id)] ??= []).push(...entity.mentions.map(mention => [mention.start, mention.end]));
  const gold = record.relations.map(relation => {
    const canonical = mapping[relation.label];
    if (canonical === undefined || !(canonical in names)) throw Error(`${record.id}: ${relation.label} has no canonical relation in ${record.source}`);
    return [String(find(relation.subject)), String(find(relation.object)), names[canonical]];
  });
  documents.push({ id: record.id, gold, names: spans });
}
if (documents.length !== wanted.size) throw Error(`${documents.length} of ${wanted.size} cohort records found`);
writeFileSync(paths[0], JSON.stringify(documents));
writeFileSync(paths[1], JSON.stringify(names));
writeFileSync(paths[2], JSON.stringify(config.ontology.labels));
console.log(JSON.stringify({ documents: documents.length, facts: documents.reduce((sum, document) => sum + document.gold.length, 0), out }));
