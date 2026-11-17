// Usage: bun rank-cuda-launches.mjs TRACE.sqlite PHASES.jsonl OUTPUT.json
// Export SQLite with nsys --ts-normalize=true so API and phase clocks are UTC.
// CUDA correlations give exact kernel/API counts and times. Phase attribution is
// host enqueue scope, not a sampled Rust backtrace or an additive GPU critical path.
import {Database} from 'bun:sqlite';
import {readFile,writeFile} from 'node:fs/promises';
const [trace,phasesPath,output]=process.argv.slice(2);
if(!trace||!phasesPath||!output)throw Error('Expected TRACE.sqlite PHASES.jsonl OUTPUT.json');
const phases=(await readFile(phasesPath,'utf8')).trim().split('\n').map(JSON.parse);
const begin=new Map();const spans=[];
for(const row of phases){if(row.kind==='phase_begin')begin.set(row.id,row);if(row.kind==='phase_end'){const first=begin.get(row.id);if(first)spans.push({name:first.phase,start:first.unix_time*1e9,end:row.unix_time*1e9});}}
const updates=spans.filter(p=>p.name==='update');
if(!updates.length)throw Error('Missing completed update intervals');
const inUpdate=t=>updates.some(p=>t>=p.start&&t<=p.end);
const db=new Database(trace,{readonly:true});
const names=new Map(db.query('SELECT id,value FROM StringIds').all().map(r=>[r.id,r.value]));
const category=name=>name.startsWith('matmul')?'matmul':/reduce_kernel/.test(name)?'reduction':/select|gather|scatter/.test(name)?'indexing':/binop|mask_fill|kernel_cmp|unary|cast/.test(name)?'elementwise_masks':'custom';
const active=[];const boundary=[];
for(const span of spans){boundary.push({...span,time:span.start,open:true});boundary.push({...span,time:span.end,open:false});}
boundary.sort((a,b)=>a.time-b.time||Number(a.open)-Number(b.open));
let cursor=0;const scopes=new Map(),kernels=new Map(),apis=new Map();
const kernelByCorrelation=new Map(db.query('SELECT correlationId,demangledName,sum(end-start) ns,count(*) calls FROM CUPTI_ACTIVITY_KIND_KERNEL GROUP BY correlationId,demangledName').all().map(r=>[r.correlationId,r]));
function add(map,key,host=0,gpu=0,calls=1){const row=map.get(key)??{name:key,calls:0,host_seconds:0,gpu_seconds:0};row.calls+=calls;row.host_seconds+=host*1e-9;row.gpu_seconds+=gpu*1e-9;map.set(key,row);}
for(const row of db.query('SELECT start,end-start host_ns,nameId,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start').iterate()){
 if(!inUpdate(row.start))continue;
 while(cursor<boundary.length&&boundary[cursor].time<=row.start){const p=boundary[cursor++];if(p.open)active.push(p);else{const i=active.findIndex(a=>a.start===p.start&&a.end===p.end&&a.name===p.name);if(i>=0)active.splice(i,1);}}
 const scope=active.reduce((best,p)=>!best||p.start>best.start?p:best,null)?.name??'unscoped';
 const name=names.get(row.nameId);add(apis,name,row.host_ns);
 const kernel=kernelByCorrelation.get(row.correlationId);
 if(name==='cuLaunchKernel'&&kernel){const n=names.get(kernel.demangledName);add(kernels,n,row.host_ns,kernel.ns,kernel.calls);add(scopes,scope+' / '+category(n),row.host_ns,kernel.ns,kernel.calls);}
 else if(/Synchronize|ModuleLoad|MemAlloc|MemFree|MemcpyHtoD/.test(name))add(scopes,scope+' / '+name,row.host_ns);
}
const sorted=map=>[...map.values()].sort((a,b)=>b.calls-a.calls);
const result={scope:'Completed update host enqueue windows; GPU timestamps correlated by CUPTI correlationId',updates:updates.length,attribution_limit:'No CUDA callchains or NVTX ranges captured: Rust call sites require source-based inference. Host phases describe enqueue/drain scope; delayed fusion execution can move work to a later scope.',kernels_by_count:sorted(kernels),kernels_by_host_time:sorted(kernels).sort((a,b)=>b.host_seconds-a.host_seconds),scopes_by_count:sorted(scopes),scopes_by_host_time:sorted(scopes).sort((a,b)=>b.host_seconds-a.host_seconds),api:sorted(apis)};
await writeFile(output,JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify({updates:result.updates,kernels:result.kernels_by_count.slice(0,16),scopes:result.scopes_by_count.slice(0,20),host_scopes:result.scopes_by_host_time.slice(0,15),api:result.api},null,2));
