#!/usr/bin/env bun
// H042 fixed-checkpoint adapter for runner.mjs; never starts production.
import {readFile,copyFile,mkdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
const root='/home/christos/dre-scratch/H042-surrogate-completion';
const cohortSha='297a2f6ea1b6e63de9bf96932b135a249ce87cf51c1c32ffac9e4592eb131947';
const json=async path=>JSON.parse(await readFile(path,'utf8'));
const sha=async path=>{const hash=createHash('sha256');for await(const chunk of Bun.file(path).stream())hash.update(chunk);return hash.digest('hex');};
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
const leasePath=root+'/lease-'+reservation.pid+'.json';
if(!await Bun.file(leasePath).exists())await Bun.write(leasePath,JSON.stringify({started:Date.now(),reservation})+'\n');
const lease=await json(leasePath);
if(lease.reservation.start!==reservation.start||lease.reservation.batch!==reservation.batch)throw Error('GPU lease identity differs');
const remaining=Math.floor((lease.started+1800000-Date.now())/1000)-30;
if(remaining<=0)throw Error('Registered30-minute diagnostic lease exhausted, including termination allowance; evidence incomplete');
const active=Bun.spawn(['systemctl','--user','is-active','--quiet','dre-shared-scorer-20261101.service'],{stdout:'ignore',stderr:'ignore'});
if(await active.exited===0)throw Error('Owner-paused production must remain stopped');
const identity={model_sha256:await sha(bundle+'/model.bpk'),manifest_sha256:await sha(bundle+'/manifest.json'),cohort_sha256:runtime.cohort_sha256,evaluator_sha256:runtime.executable_sha256};
const prefix=root+'/cache-'+role+'-'+createHash('sha256').update(JSON.stringify(identity)).digest('hex');
const laws={control:'original_hidden_conditioned_v1',treatment:'restricted_support_m4_checked_negative_v1'};
const cached=prefix+'.'+laws[arm]+'.json';
if(!await Bun.file(cached).exists()){
 if(await Bun.file(prefix+'.progress.jsonl').exists())throw Error('Prior incomplete diagnostic evidence exists; no automatic retry');
 await mkdir(root,{recursive:true});
 const child=Bun.spawn(['flock','-w','0','/tmp/dre-gpu.lock','timeout','--foreground','--signal=TERM','--kill-after=30',String(remaining),'taskset','-c','5-9,15-19',runtime.executable,
  '--ignored','--exact','train::production_loop::source_training::triplet::completion_target_diagnostic_tests::native_surrogate_completion_diagnostic','--nocapture','--test-threads=1'],
  {stdout:Bun.file(prefix+'.log'),stderr:'inherit',env:{...process.env,BURN_DEVICE:'cuda',DRE_H042_RUN:'1',DRE_H042_ROLE:role,DRE_H042_INPUT:bundle,DRE_H042_COHORT:runtime.cohort,DRE_H042_OUTPUT:prefix}});
 const code=await child.exited;if(code!==0)throw Error('H042 CUDA diagnostic exited '+code+'; production remains stopped');
}
const report=await json(cached);
if(report.model_sha256!==identity.model_sha256||report.evaluator_sha256!==identity.evaluator_sha256||report.cohort.sha256!==identity.cohort_sha256||report.cohort.document_count!==count||report.completion_law!==laws[arm])throw Error('Cached diagnostic identities differ');
if(role==='pre'&&report.checkpoint_step!==7992)throw Error('Pre-onset report step differs from7992');
await copyFile(cached,output);
console.log(JSON.stringify({arm,role,report:output,...identity,documents:count,production_restarted:false}));
