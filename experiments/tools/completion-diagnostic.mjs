#!/usr/bin/env bun
// H042 fixed-checkpoint adapter for runner.mjs; never starts production.
import {readFile,copyFile,mkdir,open,rename} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {dirname} from 'node:path';
import {spawn} from 'node:child_process';
const root='/home/christos/dre-scratch/H042-surrogate-completion';
const cohortSha='297a2f6ea1b6e63de9bf96932b135a249ce87cf51c1c32ffac9e4592eb131947';
const json=async path=>JSON.parse(await readFile(path,'utf8'));
const sha=async path=>{const hash=createHash('sha256');for await(const chunk of Bun.file(path).stream())hash.update(chunk);return hash.digest('hex');};
async function saveAtomic(path,value){
 if(await Bun.file(path).exists())throw Error('Refusing to replace saved diagnostic evidence: '+path);
 const temporary=path+'.tmp-'+process.pid,file=await open(temporary,'wx');
 try{await file.writeFile(JSON.stringify(value)+'\n');await file.sync();}finally{await file.close();}
 await rename(temporary,path);
 const directory=await open(dirname(path),'r');try{await directory.sync();}finally{await directory.close();}
}
async function collectBatches(child,prefix,chosen,identity,checkpointStep,started){
 const sink=Bun.file(prefix+'.log').writer(),decoder=new TextDecoder(),states=new Map(chosen.map(item=>[item.index,{expected:item.count,count:0,micros:new Map()}]));
 let pending='',previousEnd=started,completed=0;
 try{
  for await(const chunk of child.stdout){
   sink.write(chunk);await sink.flush();pending+=decoder.decode(chunk,{stream:true});
   let newline;
   while((newline=pending.indexOf('\n'))>=0){
    const line=pending.slice(0,newline);pending=pending.slice(newline+1);
    const match=/\bH042_SCORED checkpoint=(\d+) batch=(\d+) micro=(\d+) documents=(\d+)\b/.exec(line);
    if(!match)continue;
    const [,step,batch,micro,documents]=match.map(Number),state=states.get(batch);
    if(step!==checkpointStep||!state||state.micros.has(micro))throw Error('Unexpected completed diagnostic microbatch');
    state.micros.set(micro,documents);state.count+=documents;
    if(state.count>state.expected)throw Error('Completed diagnostic batch exceeds frozen cardinality');
    if(state.count!==state.expected)continue;
    const ended=Date.now(),seconds=(ended-previousEnd)/1000;previousEnd=ended;
    const text=await readFile(prefix+'.progress.jsonl','utf8'),lastNewline=text.lastIndexOf('\n');
    const rows=text.slice(0,lastNewline).split('\n').filter(row=>row.includes('"kind":"completed_microbatch"')).map(row=>JSON.parse(row)).filter(row=>row.batch===batch);
    const journalMicros=new Set(rows.map(row=>row.microbatch));
    if(journalMicros.size!==rows.length||rows.length!==state.micros.size||rows.some(row=>state.micros.get(row.microbatch)!==row.control.length||row.control.length!==row.treatment.length))throw Error('Stdout and durable microbatch identities differ');
    const control=rows.flatMap(row=>row.control),treatment=rows.flatMap(row=>row.treatment);
    if(control.length!==state.expected||treatment.length!==state.expected)throw Error('Durable batch evidence is incomplete');
    const path=prefix+'.batch-'+batch+'.json',summary={role,batch,checkpoint_step:step,documents:state.count,seconds,
     wall_scope:completed===0?'Native process start through first batch completion, including checkpoint load and CUDA warmup':'Previous batch completion through this batch completion',
     report:path,hard_cap_seconds:7200,...identity};
    await saveAtomic(path,{format:'dre-completion-batch-1',...summary,control,treatment});
    if(completed===0)await saveAtomic(root+'/first-batch-'+role+'.json',summary);
    completed++;console.log('H042_BATCH_COMPLETE '+JSON.stringify(summary));
   }
  }
  if(completed!==chosen.length||[...states.values()].some(state=>state.count!==state.expected))throw Error('Native output omitted a completed batch receipt; preserve journal without inventing timing');
 }finally{await sink.end();}
}
async function runDiagnostic(args,environment,prefix,chosen,identity,checkpointStep){
 const child=spawn(args[0],args.slice(1),{detached:true,stdio:['ignore','pipe','inherit'],env:environment});
 let closed=false,termination=null;
 const exited=new Promise((resolve,reject)=>{child.once('error',reject);child.once('close',(code,signal)=>{closed=true;resolve({code,signal});});});
 const send=signal=>{try{process.kill(-child.pid,signal);}catch(error){if(error.code!=='ESRCH')throw error;}};
 const terminate=()=>termination??=(async()=>{
  if(closed||!child.pid)return;
  send('SIGTERM');
  let escalationError=null;
  const timer=setTimeout(()=>{try{send('SIGKILL');}catch(error){escalationError=error;}},30000);
  try{await exited;}finally{clearTimeout(timer);}
  if(escalationError)throw escalationError;
 })();
 const handlers=Object.fromEntries(['SIGINT','SIGTERM','SIGHUP'].map(signal=>[signal,()=>{void terminate().catch(error=>{console.error(error);process.exitCode=1;});}]));
 for(const [signal,handler]of Object.entries(handlers))process.on(signal,handler);
 try{
  const [result]=await Promise.all([exited,collectBatches(child,prefix,chosen,identity,checkpointStep,Date.now())]);
  if(result.code!==0)throw Error('H042 CUDA diagnostic exited '+JSON.stringify(result)+'; production remains stopped');
 }catch(error){await terminate();throw error;}
 finally{for(const [signal,handler]of Object.entries(handlers))process.off(signal,handler);}
}

const values=new Map();const args=process.argv.slice(2);
for(let i=0;i<args.length;i+=2){if(!args[i]?.startsWith('--')||!args[i+1]||values.has(args[i]))throw Error('Expected unique --key value arguments');values.set(args[i],args[i+1]);}
const required=name=>{const value=values.get(name);if(!value)throw Error('Missing '+name);return value;};
const bundle=required('--bundle'),output=required('--output'),role=required('--checkpoint-role'),arm=required('--law');
if(!['current','pre'].includes(role)||!['control','treatment'].includes(arm))throw Error('Invalid H042 arm/checkpoint');
if(required('--modes')!=='proposed'||required('--threads')!=='1'||!/^\d+$/.test(required('--bootstrap')))throw Error('Unexpected runner settings');
const documents=Number(required('--documents'));if(!Number.isSafeInteger(documents)||documents<1)throw Error('Invalid fixed document count');
const runtime=await json(root+'/runtime.json'),approval=await json(root+'/spread-evidence.json');
if(approval.targets_spread!==true||await sha(approval.path)!==approval.sha256)throw Error('Missing unchanged positive target-spread evidence');
if(await sha(runtime.executable)!==runtime.executable_sha256)throw Error('Diagnostic executable bytes changed');
const cohort=await json(runtime.cohort);const sorted=cohort.batches.map((batch,index)=>({index,count:batch.records.length})).sort((a,b)=>a.count-b.count||a.index-b.index);
const chosen=[sorted.find(x=>x.count===sorted.at(-1).count),sorted[0]];const count=chosen.reduce((n,x)=>n+x.count,0);
if(documents!==98||count!==98||runtime.cohort_document_count!==98||runtime.cohort_sha256!==cohortSha||await sha(runtime.cohort)!==cohortSha)throw Error('Registered frozen cohort/cardinality changed');
const resume=await json(bundle+'/resume.json');if(role==='pre'&&resume.next_step!==7992)throw Error('Pre-onset checkpoint is not7992');
const reservation=await json('/home/christos/dre-scratch/experiments/runner.lock');
if(!Number.isSafeInteger(reservation.pid)||!await Bun.file('/proc/'+reservation.pid+'/stat').exists())throw Error('Live runner reservation required');
const leasePath=root+'/lease-'+reservation.pid+'-'+role+'.json';
if(!await Bun.file(leasePath).exists())await Bun.write(leasePath,JSON.stringify({started:Date.now(),reservation})+'\n');
const lease=await json(leasePath);
if(lease.reservation.start!==reservation.start||lease.reservation.batch!==reservation.batch)throw Error('GPU lease identity differs');
const active=Bun.spawn(['systemctl','--user','is-active','--quiet','dre-shared-scorer-20261101.service'],{stdout:'ignore',stderr:'ignore'});
if(await active.exited===0)throw Error('Owner-paused production must remain stopped');
const identity={model_sha256:await sha(bundle+'/model.bpk'),manifest_sha256:await sha(bundle+'/manifest.json'),cohort_sha256:runtime.cohort_sha256,evaluator_sha256:runtime.executable_sha256};
const prefix=root+'/cache-'+role+'-'+createHash('sha256').update(JSON.stringify(identity)).digest('hex');
const laws={control:'original_hidden_conditioned_v1',treatment:'restricted_support_m4_checked_negative_v1'};
const cached=prefix+'.'+laws[arm]+'.json';
if(!await Bun.file(cached).exists()){
 if(await Bun.file(prefix+'.progress.jsonl').exists()||await Bun.file(prefix+'.log').exists())throw Error('Prior incomplete diagnostic evidence exists; no automatic retry');
 await mkdir(root,{recursive:true});
 const remaining=Math.floor((lease.started+7200000-Date.now())/1000)-30;
 if(remaining<=0)throw Error('Checkpoint diagnostic120-minute hard cap exhausted, including termination allowance; evidence incomplete');
 await runDiagnostic(['flock','--no-fork','-w','0','/tmp/dre-gpu.lock','timeout','--foreground','--signal=TERM','--kill-after=30',String(remaining),'taskset','-c','5-9,15-19',runtime.executable,
  '--ignored','--exact','train::production_loop::source_training::triplet::completion_target_diagnostic_tests::native_surrogate_completion_diagnostic','--nocapture','--test-threads=1'],
  {...process.env,BURN_DEVICE:'cuda',DRE_H042_RUN:'1',DRE_H042_ROLE:role,DRE_H042_INPUT:bundle,DRE_H042_COHORT:runtime.cohort,DRE_H042_OUTPUT:prefix},
  prefix,chosen,identity,resume.next_step);
}
const report=await json(cached);
if(report.model_sha256!==identity.model_sha256||report.evaluator_sha256!==identity.evaluator_sha256||report.cohort.sha256!==identity.cohort_sha256||report.cohort.document_count!==count||report.completion_law!==laws[arm])throw Error('Cached diagnostic identities differ');
if(role==='pre'&&report.checkpoint_step!==7992)throw Error('Pre-onset report step differs from7992');
await copyFile(cached,output);
console.log(JSON.stringify({arm,role,report:output,...identity,documents:count,production_restarted:false}));
