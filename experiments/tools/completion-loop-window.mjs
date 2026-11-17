#!/usr/bin/env bun
// Build and prepare outside the pause; run acquires both shared GPU reservations.
import {open,readFile,writeFile,copyFile,mkdir,readdir,unlink} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {join} from 'node:path';
const root='/home/christos/dre-scratch/completion-loop-20261117';
const production='/home/christos/dre-scratch/triplet-runs/gaussian-soft-diffusion-20261116-2270f00-source7923-20261116T204301Z/run';
const service='dre-shared-scorer-20261101.service',timers=['dre-soft-diffusion-scheduled40-20261112.timer','dre-soft-diffusion-heartbeat-20261112.timer'];
const lock='/home/christos/dre-scratch/experiments/runner.lock';
const marker='/home/christos/dre-scratch/refinement-training-exposure-20261112/scheduled40doc/pause-marker.json';
const test='train::production_loop::source_training::triplet::completion_loop_diagnostic_tests::native_completion_loop_diagnostic';
const env={...process.env,PATH:'/home/christos/.bun/bin:/home/christos/.cargo/bin:/usr/local/cuda-13.0/bin:'+process.env.PATH,
 LD_LIBRARY_PATH:'/usr/local/lib:/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64:'+(process.env.LD_LIBRARY_PATH??''),
 BURN_DEVICE:'cuda',RUST_BACKTRACE:'1',RUST_MIN_STACK:'16777216',DRE_CUDA_MEMORY_LIMIT_BYTES:'80000000000',DRE_CUDA_MEMORY_RESERVE_BYTES:'27000000000',
 CUDA_CACHE_MAXSIZE:'8589934592',CUDA_CACHE_PATH:'/home/christos/dre-scratch/cubecl/cuda-driver-v8-ce5733ab24576ef9ab4ab702b7ab0420072f41f5',CUBECL_ENVIRONMENT:'triplet-exact-output-20261031-radius24',DRE_COMPLETION_DIAGNOSTIC_COHORT:root+'/cohort.json'};
let child;
async function command(args,{log,extraEnv={},allowFailure=false,group=false}={}){
 const file=log?await open(log,'w'):null,output=file?.fd??'pipe';
 child=Bun.spawn(args,{env:{...env,...extraEnv},stdout:output,stderr:log?output:'pipe',detached:group});
 const proc=child;const text=log?'':await new Response(proc.stdout).text();const error=log?'':await new Response(proc.stderr).text();const code=await proc.exited;
 if(file)await file.close();
 if(child===proc)child=undefined;if(code&&!allowFailure)throw Error(`${args.join(' ')} exited ${code}: ${error}`);return {code,text:text.trim(),error};
}
const system=(...args)=>command(['systemctl','--user',...args]);
async function active(unit){return (await command(['systemctl','--user','is-active',unit],{allowFailure:true})).text;}
const json=async path=>JSON.parse(await readFile(path,'utf8'));
async function save(path,value){await writeFile(path,JSON.stringify(value,null,2)+'\n',{flag:'wx'});}
async function sha(path){const hash=createHash('sha256');for await(const chunk of Bun.file(path).stream())hash.update(chunk);return hash.digest('hex');}
async function copyBundle(source,target){await mkdir(target);for(const entry of await readdir(source,{withFileTypes:true})){
 if(!entry.isFile())throw Error('Unexpected checkpoint subdirectory');await copyFile(join(source,entry.name),join(target,entry.name));}
 const manifest=await json(join(target,'manifest.json'));for(const entry of manifest.files){if(await sha(join(target,entry.file))!==entry.sha256)throw Error('Copied checkpoint checksum differs: '+entry.file);}}
async function productionHashes(){const result={};for(const name of ['best','latest'])for(const file of (await readdir(join(production,name))).sort())result[name+'/'+file]=await sha(join(production,name,file));return result;}
async function arm(mode,input,output){const executable=(await readFile(root+'/executable','utf8')).trim();
 await command(['timeout','--foreground','--signal=TERM','--kill-after=30',input===root+'/current'?'3600':'2700','taskset','-c','5-9,15-19',executable,'--ignored','--exact',test,'--nocapture','--test-threads=1'],
 {log:output.replace(/\.json$/,'.log'),extraEnv:{DRE_COMPLETION_DIAGNOSTIC_MODE:mode,DRE_COMPLETION_DIAGNOSTIC_INPUT:input,
  DRE_COMPLETION_DIAGNOSTIC_OUTPUT:output,DRE_COMPLETION_DIAGNOSTIC_COHORT:root+(mode==='prepare'?'/cohort.json':'/cohort-shaped.json')}});}
async function main(){const mode=process.argv[2];
 if(mode==='prepare'){await copyBundle(production+'/best',root+'/pre');await arm('prepare',root+'/pre',root+'/prepare.json');const cohort=await json(root+'/cohort.json');console.log(JSON.stringify({selection:cohort.selection,batches:cohort.batches.map(({records,...rest})=>rest)},null,2));return;}
 if(mode==='--locked'){
  if((await command(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'])).text)throw Error('GPU process remains after production stop');
  await copyBundle(production+'/latest',root+'/current');const before=await productionHashes();await save(root+'/production-before.json',before);
  const executable=(await readFile(root+'/executable','utf8')).trim();
  await save(root+'/runtime.json',{started:new Date().toISOString(),executable,executable_sha256:await sha(executable),
   build_source:(await readFile(root+'/build-source','utf8')).trim(),build_log_sha256:await sha(root+'/build.log'),
   source_sha256:await sha(root+'/source/src/train/completion_loop_diagnostic_tests.rs'),
   arm_order:['current','pre'],arm_limits_seconds:{current:3600,pre:2700},
   gpu:(await command(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'])).text,
   environment:Object.fromEntries(Object.entries({...env,DRE_COMPLETION_DIAGNOSTIC_MODE:'measure',
    DRE_COMPLETION_DIAGNOSTIC_COHORT:root+'/cohort-shaped.json'}).filter(([key])=>/^(BURN_|DRE_|CUDA_|CUBECL_|RUST_)/.test(key)))});
  console.log('GPU_WINDOW_READY',new Date().toISOString());
  await arm('measure',root+'/current',root+'/current.json');console.log('CURRENT_ARM_SAVED',new Date().toISOString());
  await arm('measure',root+'/pre',root+'/pre.json');console.log('BASELINE_ARM_SAVED',new Date().toISOString());
  const after=await productionHashes();await save(root+'/production-after.json',after);if(JSON.stringify(before)!==JSON.stringify(after))throw Error('Production checkpoint bytes changed during diagnostic');return;
 }
 if(mode!=='run')throw Error('Use prepare or run');
 const initialService=await active(service);if(!['inactive','failed'].includes(initialService))throw Error('Owner-paused production must already be stopped');
 const timerStates=await Promise.all(timers.map(active));const reservation=await open(lock,'wx');
 await reservation.writeFile(JSON.stringify({pid:process.pid,entry:'completion-loop-read-only-20261117',started:new Date().toISOString()}));await reservation.close();
 let savedStep;let originalError;
 try{
  await system('stop',...timers);await system('stop','dre-soft-diffusion-heartbeat-20261112.service');
  const deadline=Date.now()+900000;while(!['inactive','failed'].includes(await active('dre-soft-diffusion-scheduled40-20261112.service'))){if(Date.now()>deadline)throw Error('Existing scheduled diagnostic did not finish');await Bun.sleep(2000);}
  if(await Bun.file(marker).exists())throw Error('Another production pause marker exists');
  savedStep=(await json(production+'/latest/resume.json')).next_step;
  await command(['flock','-w','300','/tmp/dre-gpu.lock',process.execPath,import.meta.path,'--locked'],{log:root+'/gpu-window.log',group:true});
 }catch(error){originalError=error;}
 finally{
  const finalService=await active(service),gpu=(await command(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'])).text;
  await save(root+'/restored.json',{time:new Date().toISOString(),owner_decision:'keep production deliberately paused; do not restart',
   service_before:initialService,service_active:finalService,saved_step:savedStep,training_resumed:false,production_paused_by_owner:true,
   production_state_matches_owner_decision:['inactive','failed'].includes(finalService),timer_states_before:timerStates,
   timer_states_after:await Promise.all(timers.map(active)),gpu_processes:gpu});
  if(!['inactive','failed'].includes(finalService)||gpu)originalError??=Error('Owner-paused production or exclusive GPU state changed');
  if((await json(lock)).pid!==process.pid)throw Error('Runner reservation owner changed');await unlink(lock);
 }
 if(originalError)throw originalError;console.log('DIAGNOSTIC_WINDOW_DONE',new Date().toISOString());
}
for(const signal of ['SIGINT','SIGTERM','SIGHUP'])process.on(signal,()=>{if(child){try{process.kill(-child.pid,'SIGTERM');}catch{child.kill('SIGTERM');}}});
await main();
