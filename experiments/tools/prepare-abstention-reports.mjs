#!/usr/bin/env bun
// Output-only rejection after the existing document selection: never reselect a tuple.
import {mkdir,open,readFile} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {isDeepStrictEqual} from 'node:util';
import {validateEntryFile} from './validate-entry.mjs';
import {decide,reportIdentity} from './decide.mjs';
const sha=bytes=>new Bun.CryptoHasher('sha256').update(bytes).digest('hex');
const fail=message=>{throw Error(message);};
export function frozenManifest(expected,bytes){
  const manifest=JSON.parse(bytes);
  if(expected.manifest_sha256!==sha(bytes)||!isDeepStrictEqual(expected.manifest,manifest))fail('Step0 frozen cohort differs');
  return manifest;
}
export function replayStep(document,step,tau){
  const summary=document.diffusion?.steps?.find(row=>row.step===step);
  if(!summary)fail(`missing actual step ${step}: ${document.id}`);
  const rows=document.diffusion.rows.filter(row=>row.step===step);
  if(rows.length!==summary.emitted_slots)fail(`incomplete emitted rows: ${document.id}/${step}`);
  const slots=new Set(),right=new Set(),wrong=new Set(),raw=new Set();let unjudged=0,emitted=0;
  for(const row of rows){
    if(row.document!==document.id||row.record_sha256!==document.record_sha256||row.source!==document.source||row.language!==document.language
      ||slots.has(row.slot)||!Number.isInteger(row.slot)||row.slot<0||row.slot>=summary.slots
      ||![row.fact_probability,row.empty_probability].every(p=>Number.isFinite(p)&&p>=0&&p<=1))fail(`invalid emitted row: ${document.id}/${step}`);
    slots.add(row.slot);
    if(row.fact_probability<tau)continue;
    emitted++;raw.add(JSON.stringify([row.subject,row.predicate_id,row.object]));
    if(!row.judged_right.length&&!row.judged_wrong.length)unjudged++;
    for(const triple of row.judged_right)right.add(JSON.stringify(triple));
    for(const triple of row.judged_wrong)wrong.add(JSON.stringify(triple));
  }
  const gold=summary.counts[0]+summary.counts[2];
  const counts={tp:right.size,fp:wrong.size,fn_:gold-right.size};
  if(counts.fn_<0)fail('more true positives than gold');
  if(tau===0&&JSON.stringify([counts.tp,counts.fp,counts.fn_])!==JSON.stringify(summary.counts))fail(`zero-floor native counts differ: ${document.id}/${step}`);
  return {counts,emitted_slots:emitted,distinct_raw_facts:raw.size,unjudged_slots:unjudged};
}
export function micro(rows){
  const total=rows.reduce((a,row)=>{for(const key of ['tp','fp','fn_'])a[key]+=row.counts[key];
    for(const key of ['emitted_slots','distinct_raw_facts','unjudged_slots'])a[key]+=row[key];return a;},
    {tp:0,fp:0,fn_:0,emitted_slots:0,distinct_raw_facts:0,unjudged_slots:0});
  const ratio=(n,d)=>d?n/d:0;
  return {...total,precision:ratio(total.tp,total.tp+total.fp),recall:ratio(total.tp,total.tp+total.fn_),f1:ratio(2*total.tp,2*total.tp+total.fp+total.fn_)};
}
export function chooseThreshold(documents,step){
  const total=micro(documents.map(document=>replayStep(document,step,0)));
  const events=[];
  const rawKey=row=>JSON.stringify([row.subject,row.predicate_id,row.object]);
  const increment=(map,key)=>map.set(key,(map.get(key)??0)+1);
  for(const document of documents){
    const state={right:new Map(),wrong:new Map(),raw:new Map()};
    for(const row of document.diffusion.rows.filter(row=>row.step===step)){
      for(const triple of row.judged_right)increment(state.right,JSON.stringify(triple));
      for(const triple of row.judged_wrong)increment(state.wrong,JSON.stringify(triple));
      increment(state.raw,rawKey(row));events.push({row,state});
    }
  }
  events.sort((a,b)=>a.row.fact_probability-b.row.fact_probability);
  const thresholds=[...new Set([0,...events.map(({row})=>row.fact_probability)])];
  const remove=(map,key)=>{const n=map.get(key);if(n===1){map.delete(key);return true;}map.set(key,n-1);return false;};
  const curve=[];let cursor=0;
  for(const tau of thresholds){
    while(cursor<events.length&&events[cursor].row.fact_probability<tau){
      const {row,state}=events[cursor++];total.emitted_slots--;
      if(!row.judged_right.length&&!row.judged_wrong.length)total.unjudged_slots--;
      if(remove(state.raw,rawKey(row)))total.distinct_raw_facts--;
      for(const triple of row.judged_right)if(remove(state.right,JSON.stringify(triple))){total.tp--;total.fn_++;}
      for(const triple of row.judged_wrong)if(remove(state.wrong,JSON.stringify(triple)))total.fp--;
    }
    const ratio=(n,d)=>d?n/d:0;
    curve.push({...total,tau,precision:ratio(total.tp,total.tp+total.fp),recall:ratio(total.tp,total.tp+total.fn_),
      f1:ratio(2*total.tp,2*total.tp+total.fp+total.fn_)});
  }
  const chosen=curve.reduce((best,row)=>row.f1>best.f1?row:best);
  return {tau:chosen.tau,curve};
}
export async function main(args=Bun.argv.slice(2)){
  if(args.length!==1)fail('usage: prepare-abstention-reports.mjs COMMITTED_ENTRY.json');
  const started=performance.now();const {entry,commit}=await validateEntryFile(resolve(args[0]));
  if(entry.id!=='H017-circuit-probability-abstention'||entry.review.status!=='approved')fail('approved H017 registration required');
  const inputPath=entry.source.step0_report,cohortPath=entry.source.cohort_manifest;
  const [inputBytes,cohortBytes]=await Promise.all([readFile(inputPath),readFile(cohortPath)]);
  const input=JSON.parse(inputBytes),cohort=frozenManifest(input.cohort,cohortBytes);
  if(cohort.source_sha256!==entry.source.source_file_sha256||sha(await readFile(cohort.source_file))!==cohort.source_sha256)fail('cohort source bytes changed');
  const documents=input.modes?.proposed_entities?.documents;
  if(!Array.isArray(documents)||documents.length!==40||cohort.records.length!==40)fail('complete 40-document Step0 report required');
  if(input.modes.proposed_entities.documents_skipped!==0)fail('Step0 skipped documents');
  const records=input.cohort.records;
  reportIdentity(input);
  if(!Array.isArray(records)||records.length!==40)fail('Step0 lacks canonical cohort records');
  const byHash=new Map();const partition=new Map();
  for(let index=0;index<40;index++){
    const row=records[index],frozen=cohort.records[index],document=documents[index];
    if(['id','source','language','line_sha256','partition'].some(k=>row[k]!==frozen[k])
      ||['id','source','language','record_sha256'].some(k=>document[k]!==row[k])||byHash.has(row.record_sha256))fail('cohort identity/order/uniqueness mismatch');
    if(document.diffusion.record_sha256!==row.record_sha256)fail('diffusion record differs');
    byHash.set(row.record_sha256,document);partition.set(row.record_sha256,row.partition);
    if(JSON.stringify(document.diffusion.steps.map(s=>s.step))!==JSON.stringify([1,2,3,4]))fail('all four executed steps required');
    for(const step of [1,2,3,4])replayStep(document,step,0);
    const final=replayStep(document,4,0).counts;
    if(['tp','fp','fn_'].some(k=>final[k]!==document.counts[k]))fail('last step differs from native final referee');
  }
  const choosing=documents.filter(d=>partition.get(d.record_sha256)==='choosing');
  const reporting=documents.filter(d=>partition.get(d.record_sha256)==='report');
  if(choosing.length!==20||reporting.length!==20)fail('fixed choosing/report half sizes changed');
  const {tau,curve}=chooseThreshold(choosing,4);
  const prepBytes=await readFile(fileURLToPath(import.meta.url));
  const evaluator=sha(Buffer.concat([prepBytes,Buffer.from(input.evaluator_sha256)]));
  const reportRecords=records.filter(row=>row.partition==='report');
  const makeReport=floor=>({...input,evaluator_sha256:evaluator,output_floor:floor,
    cohort:{...input.cohort,sha256:sha(JSON.stringify(reportRecords)),records:reportRecords,record_rows:20,unique_record_hashes:20,duplicate_record_rows:0},
    modes:{proposed_entities:{documents:reporting.map(document=>{
      const steps=[1,2,3,4].map(step=>({step,...replayStep(document,step,floor)}));
      return {id:document.id,source:document.source,language:document.language,record_sha256:document.record_sha256,
        counts:steps.at(-1).counts,step_counts:steps.map(row=>[row.step,[row.counts.tp,row.counts.fp,row.counts.fn_]]),
        output_diagnostics:steps,fixed_target_gold_likelihood:document.diffusion.steps.map(({step,fixed_target_gold_log_p_sum,fixed_target_gold_targets,gold_likelihood_unavailable_documents})=>
          ({step,fixed_target_gold_log_p_sum,fixed_target_gold_targets,gold_likelihood_unavailable_documents}))};
    }),documents_skipped:0}}});
  const control=makeReport(0),treatment=makeReport(tau);
  const comparison=decide(entry,control,treatment);
  const directory=join('/home/christos/dre-scratch/experiments',entry.id,'offline');
  await mkdir(join('/home/christos/dre-scratch/experiments',entry.id),{recursive:true});
  await mkdir(directory,{recursive:false});
  const save=async(name,value)=>{const file=await open(join(directory,name),'wx');try{await file.writeFile(JSON.stringify(value,null,2)+'\n');}finally{await file.close();}};
  await save('control.json',control);await save('treatment.json',treatment);
  await save('choosing-curve.json',{tau,curve,rule:entry.mechanism,report_half_not_used_for_selection:true});
  await save('paired-diagnostics.json',{comparison,per_step:[1,2,3,4].map(step=>({step,
    control:micro(reporting.map(d=>replayStep(d,step,0))),treatment:micro(reporting.map(d=>replayStep(d,step,tau)))}))});
  await save('provenance.json',{entry_commit:commit,entry_sha256:sha(await readFile(args[0])),input:inputPath,input_sha256:sha(inputBytes),cohort:cohortPath,cohort_sha256:sha(cohortBytes),
    preparer_sha256:sha(prepBytes),input_evaluator_sha256:input.evaluator_sha256,model_sha256:input.model_sha256,tau,
    milliseconds:performance.now()-started,max_rss_bytes:process.resourceUsage().maxRSS*1024});
  console.log(JSON.stringify({directory,tau,choosing_thresholds:curve.length}));
}
if(import.meta.main)main().catch(error=>{console.error(error);process.exitCode=1;});
