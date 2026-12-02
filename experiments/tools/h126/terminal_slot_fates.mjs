// H126: what the terminal slots of each arm hold on the cells of the paired test (EMPTY, a span that is no annotated
// mention, a labelled fact or its repeat within the trajectory, a labelled pair with another relation, an unlabelled
// pair or its repeat). Read-only on the training host. usage: bun terminal_slot_fates.mjs RUN_OUT/tier2
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
const X = process.env.HOME + '/dre-scratch/experiments', R = X + '/slot-born-run-1', OUT = process.argv[2];
const meta = JSON.parse(readFileSync(join(OUT, 'meta.json'), 'utf8')), options = JSON.parse(readFileSync(meta.options_path, 'utf8'));
const COST = 'NATIVE54_DOCUMENT_COST ';
const parse = path => { const lines = readFileSync(path, 'utf8').split('\n');
  return { top: JSON.parse(lines.find(l => l.startsWith(COST)).slice(COST.length)), terminal: lines.filter(l => l.startsWith('{') && l.includes('"kind":"terminal_slot"')).map(l => JSON.parse(l)) }; };
const saved = (step, index) => { const dir = join(R, 'validation', String(step));
  for (const f of readdirSync(dir).filter(n => /^slot-\d+\.log$/.test(n))) { const log = parse(join(dir, f)); if (log.top.measurements.some(m => m.index === index)) return log; } };
const cache = new Map();
const record = r => { const path = join(options.prepared_root, r.source, r.language, 'validation.jsonl');
  if (!cache.has(path)) cache.set(path, readFileSync(path, 'utf8').split('\n'));
  return [...new Set(cache.get(path).filter(l => l.includes(JSON.stringify(r.id))))].map(l => JSON.parse(l)).find(x => x.id === r.id); };
const fate = (log, step, index) => {
  const cfg = JSON.parse(readFileSync(join(R, 'snapshots', String(step), 'config.json'), 'utf8')), none = cfg.ontology.labels.indexOf(cfg.ontology.no_relation);
  const m = log.top.measurements.find(x => x.index === index), rec = record(log.top.cohort.records[index]);
  const entityOf = new Map(); rec.entities.forEach((e, i) => e.mentions.forEach(s => entityOf.set(`${s.start}-${s.end}`, i)));
  const gold = new Set((m.gold_likelihood.calls[0]?.targets ?? []).map(t => t.entity_triple.join('|')));       // s|o|label
  const goldPairs = new Set([...gold].map(k => k.split('|').slice(0, 2).join('|')));
  const out = { slots: 0, empty: 0, hidden_relation: 0, unmapped_span: 0, labelled_fact: 0, labelled_fact_repeat: 0, labelled_pair_other_relation: 0, unlabelled_pair: 0, unlabelled_pair_repeat: 0 };
  const seen = new Map();
  for (const line of new Map(log.terminal.map(l => [`${l.row}/${l.trajectory}/${l.slot}`, l])).values()) {
    out.slots++;
    const d = line.draw;
    if (d.relation === none) { out.empty++; continue; }
    const s = entityOf.get(d.subject.join('-')), o = entityOf.get(d.object.join('-'));
    if (s === undefined || o === undefined) { out.unmapped_span++; continue; }
    const key = `${line.trajectory}|${s}|${o}|${d.relation}`, repeat = seen.has(key); seen.set(key, true);
    if (gold.has(`${s}|${o}|${d.relation}`)) out[repeat ? 'labelled_fact_repeat' : 'labelled_fact']++;
    else if (goldPairs.has(`${s}|${o}`)) out.labelled_pair_other_relation++;
    else out[repeat ? 'unlabelled_pair_repeat' : 'unlabelled_pair']++;
  }
  return out;
};
const add = (a, b) => { for (const k in b) a[k] = (a[k] ?? 0) + b[k]; return a; };
const c = {}, t = {};
for (const { step, index } of meta.cells) { add(c, fate(saved(step, index), step, index)); add(t, fate(parse(join(OUT, 'treatment', String(step), `doc-${index}.log`)), step, index)); }
console.log(JSON.stringify({ control: c, treatment: t, extra: Object.fromEntries(Object.keys(c).map(k => [k, t[k] - c[k]])) }, null, 1));
