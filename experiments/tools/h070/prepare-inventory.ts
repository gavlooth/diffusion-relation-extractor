// Prepare record-hash membership, not a source-name or FullLabelling known_count trust rule.
// Usage: bun prepare-inventory.ts H056_MANIFEST FULL_DIR REDOCRED_TRAIN REDOCRED_VALIDATION OUTPUT
import {createHash} from "node:crypto";
type Json = null | boolean | number | string | Json[] | {[key:string]:Json};
type Span = {start:number,end:number,text:string,annotation_surfaceform?:string};
type NativeRecord = {id:string,text:string,entities:{id:number,mentions:Span[],entity_type:string,source_id:string|null}[],
  relations:{subject:number,object:number,label:string,evidence:Span[],evidence_granularity:string|null,metadata:Json}[],
  language:string,source:string,split:string,licence:string,annotation_quality:string,text_origin:string,
  source_id:string|null,source_title:string|null,converter_version:string};
type AuditRow = {source:string,language:string,id:string,name:string,half:"fit"|"evaluation",reference_strict:number,record_sha256:string};
type InventoryRow = {record_sha256:string,text_sha256:string,source:string,language:string,id:string,split:string,facts:[number,number,string][],record_json?:string};
const [manifestPath, fullDir, trainPath, validationPath, outputPath] = Bun.argv.slice(2);
if (!outputPath) throw new Error("usage: prepare-inventory.ts H056_MANIFEST FULL_DIR REDOCRED_TRAIN REDOCRED_VALIDATION OUTPUT");
const sha = (value: string) => createHash("sha256").update(value).digest("hex");
const inputs: Record<string,string> = {};
async function text(path: string) { const value = await Bun.file(path).text(); inputs[path] = sha(value); return value; }
function lines<T>(value:string):T[] { return value.split("\n").filter(Boolean).map(line => JSON.parse(line) as T); }
const manifestText = await text(manifestPath);
if (sha(manifestText) !== "3906412eb512514571773d0596d478993ea954071ffdb039626e5b6bf6b0899d") throw new Error("H056 strict manifest identity differs");
const manifest = JSON.parse(manifestText) as {documents:AuditRow[]};
const poolText = await text(`${fullDir}/pool-records.jsonl`);
if (sha(poolText) !== "d843043026e425a363434f5a7b0baabb1b2d10ae11de0af698ae87c69d253533") throw new Error("audited pool bytes differ");
const pool = new Map<string,{record:NativeRecord,raw:string}>();
for (const raw of poolText.split("\n").filter(Boolean)) {
  const record = JSON.parse(raw) as NativeRecord, key = `${record.source}/${record.language}/${record.id}`;
  if (pool.has(key)) throw new Error(`ambiguous pool identity ${key}`);
  pool.set(key,{record,raw});
}
const taskFile = JSON.parse(await text(`${fullDir}/pool-tasks/tasks.json`)) as {documents:{role:string,order:number,known:string[]}[]};
const tasks = new Map(taskFile.documents.map(task => [`${task.role}-${String(task.order).padStart(4,"0")}`,task.known]));
const verdicts = new Map(lines<{item_id:string,verdict:string}>(await text(`${fullDir}/checked/adjudication/verdicts.jsonl`)).map(row => [row.item_id,row.verdict]));
const confirmed = new Map<string,Set<string>>();
for (const item of lines<{stratum:string,item_id:string,document:string,fact:string}>(await text(`${fullDir}/checked/items.jsonl`))) {
  if (item.stratum !== "true" || verdicts.get(item.item_id) !== "true") continue;
  const facts = confirmed.get(item.document) ?? new Set<string>(); facts.add(item.fact); confirmed.set(item.document,facts);
}
function strictFacts(record:NativeRecord, known:string[], extra:Set<string>): [number,number,string][] {
  // H056 record-units.ts: groups use linked ID/type, ordered by first mention; a confirmed
  // group fact maps to the group's lowest native entity index. Preserve native source facts.
  const groups = new Map<string,{members:number[],first:number,end:number}>();
  for (const entity of record.entities) {
    const key = entity.source_id ? `${entity.source_id}\0${entity.entity_type}` : `entity\0${entity.id}`;
    const group = groups.get(key) ?? {members:[],first:Infinity,end:Infinity}; group.members.push(entity.id);
    for (const m of entity.mentions) if (m.start < group.first || m.start === group.first && m.end < group.end) { group.first=m.start; group.end=m.end; }
    groups.set(key,group);
  }
  const members = new Map<string,number[]>(), owner = new Map<number,string>();
  [...groups.values()].sort((a,b) => a.first-b.first || a.end-b.end).forEach((g,i) => {
    const name = `E${i+1}`; members.set(name,g.members.sort((a,b) => a-b)); for (const id of g.members) owner.set(id,name);
  });
  const facts = new Map<string,[number,number,string]>(), sourceGroups = new Set<string>();
  for (const f of record.relations) {
    if (f.label === "NO_RELATION") continue;
    facts.set(`${f.subject}|${f.label}|${f.object}`,[f.subject,f.object,f.label]);
    sourceGroups.add(`${owner.get(f.subject)}|${f.label}|${owner.get(f.object)}`);
  }
  const knownSet = new Set(known);
  for (const fact of extra) {
    if (knownSet.has(fact) || sourceGroups.has(fact)) continue;
    const [s,label,o] = fact.split("|"); const subject=members.get(s)?.[0], object=members.get(o)?.[0];
    if (subject === undefined || object === undefined) throw new Error(`unknown audited native entity ${fact}`);
    facts.set(`${subject}|${label}|${object}`,[subject,object,label]);
  }
  return [...facts.values()].sort((a,b) => a[0]-b[0] || a[1]-b[1] || a[2].localeCompare(b[2]));
}
const records:InventoryRow[] = [];
function add(record:NativeRecord, raw:string, split:string, facts:[number,number,string][], audited:boolean, expected?:string) {
  const record_sha256 = sha(raw);
  if (expected && expected !== record_sha256) throw new Error(`audit does not match original pool bytes: ${record.id}`);
  records.push({record_sha256,text_sha256:sha(record.text),source:record.source,language:record.language,id:record.id,split,facts,
    ...(audited ? {record_json:raw} : {})});
}
for (const row of manifest.documents) {
  const entry = pool.get(`${row.source}/${row.language}/${row.id}`);
  if (!entry || !["redfm","sredfm"].includes(entry.record.source)) throw new Error(`missing audited record ${row.id}`);
  const {record,raw} = entry;
  if (!["fit","evaluation"].includes(row.half)) throw new Error("unknown audit partition");
  const facts = strictFacts(record,tasks.get(row.name) ?? [],confirmed.get(row.name) ?? new Set());
  if (facts.length !== row.reference_strict) throw new Error(`strict native reference differs: ${row.id}`);
  add(record,raw,row.half === "fit" ? "training" : "scoring",facts,true,row.record_sha256);
}
for (const [path,split,nativeSplit] of [[trainPath,"training","train"],[validationPath,"scoring","validation"]]) {
  for (const raw of (await text(path)).split("\n").filter(Boolean)) {
    const record=JSON.parse(raw) as NativeRecord;
    if (record.source !== "redocred" || record.split !== nativeSplit || record.relations.some(fact => fact.metadata !== null)) throw new Error(`wrong or non-native Re-DocRED shard: ${path}`);
    const facts = [...new Map<string,[number,number,string]>(record.relations.filter(r => r.label !== "NO_RELATION").map(r => [`${r.subject}|${r.label}|${r.object}`,[r.subject,r.object,r.label]])).values()];
    add(record,raw,split,facts,false);
  }
}
const scoringTexts = new Set(records.filter(row => row.split === "scoring").map(row => row.text_sha256));
if (records.some(row => row.split === "training" && scoringTexts.has(row.text_sha256))) throw new Error("training/scoring text overlap");
if (new Set(records.map(row => row.record_sha256)).size !== records.length) throw new Error("duplicate trusted record");
records.sort((a,b) => a.record_sha256.localeCompare(b.record_sha256));
await Bun.write(outputPath,JSON.stringify({version:1,inputs,records})+"\n");
console.log(JSON.stringify({output:outputPath,records:records.length,training:records.filter(row => row.split === "training").length,scoring:records.filter(row => row.split === "scoring").length}));
