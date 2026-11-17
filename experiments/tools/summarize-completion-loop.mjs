#!/usr/bin/env bun
import {readFile,writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
const [directory,output]=process.argv.slice(2);if(!directory||!output)throw Error('Usage: summarize-completion-loop.mjs RAW_DIRECTORY RESULT.json');
const read=async name=>JSON.parse(await readFile(directory+'/'+name,'utf8'));
const pre=await read('pre.json'),current=await read('current.json'),restored=await read('restored.json'),runtime=await read('runtime.json');
const cohort=await read('cohort-shaped.json');
if(!restored.production_paused_by_owner||!restored.production_state_matches_owner_decision||restored.gpu_processes)throw Error('Owner-paused production and exclusive GPU state were not verified');
if(pre.cohort_sha256!==current.cohort_sha256||pre.batches.length!==10||current.batches.length!==10)throw Error('Fixed ten-batch cohort mismatch');
const before=await read('production-before.json'),after=await read('production-after.json');if(JSON.stringify(before)!==JSON.stringify(after))throw Error('Production checkpoint bytes changed');
const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
function percentile(xs,p){const values=[...xs].sort((a,b)=>a-b),index=p*(values.length-1),left=Math.floor(index);return values[left]+(values[Math.ceil(index)]-values[left])*(index-left);}
function rng(seed){let value=seed>>>0;return()=>{value+=0x6D2B79F5;let x=value;x=Math.imul(x^(x>>>15),x|1);x^=x+Math.imul(x^(x>>>7),x|61);return ((x^(x>>>14))>>>0)/4294967296;};}
function summary(xs){if(xs.some(x=>!Number.isFinite(x)))throw Error('Nonfinite metric');const random=rng(20261117),samples=[];
 for(let repeat=0;repeat<20000;repeat++){let total=0;for(let i=0;i<xs.length;i++)total+=xs[Math.floor(random()*xs.length)];samples.push(total/xs.length);}
 return {batches:xs.length,mean:mean(xs),sd:Math.sqrt(xs.reduce((s,x)=>s+(x-mean(xs))**2,0)/(xs.length-1)),ci95:[percentile(samples,.025),percentile(samples,.975)],min:Math.min(...xs),max:Math.max(...xs)};}
function metrics(batch,group){const component=batch.components.find(x=>x.component===group);if(!component)throw Error('Missing component');const docs=component.documents;
 if(docs.some(x=>x.entropy_is_tracked!==false))throw Error('Entropy unexpectedly tracked');
 const sum=field=>docs.reduce((s,x)=>s+x[field],0),slots=sum(group+'_slots');
 const rate=value=>slots?value/slots:null;
 const ceMean=sum(group+'_ce_objective'),entropyMean=sum(group+'_entropy_objective');
 const marginal=sum(group==='unknown'?'unknown_q_marginal_entropy_nats':'gold_q_entropy_nats'),chain=sum(group+'_q_entropy_nats'),whole=sum('whole_q_entropy_nats');
 const ce=rate(ceMean*batch.documents),entropy=rate(entropyMean*batch.documents);
 return {slots,slots_per_document:slots/batch.documents,ce_per_slot:ce,entropy_term_per_slot:entropy,net_per_slot:slots?ce+entropy:null,
 q_entropy_per_slot:rate(marginal),q_chain_entropy_per_slot:rate(chain),
 q_entropy_document_sum:marginal,q_entropy_per_document:marginal/batch.documents,
 q_chain_entropy_document_sum:chain,q_chain_entropy_per_document:chain/batch.documents,
 whole_q_entropy_document_sum:whole,whole_q_entropy_per_document:whole/batch.documents,
 empty_share:rate(sum(group+'_empty_mass')),relation_share:rate(sum(group+'_relation_mass')),
 ce_gradient_l2:component.ce_gradient.l2,entropy_gradient_l2:component.entropy_gradient.l2,
 observed_ce_per_gold_slot:sum('observed_ce_unweighted')/sum('gold_slots'),
 observed_ce_document_sum:sum('observed_ce_unweighted'),observed_ce_per_document:sum('observed_ce_unweighted')/batch.documents,
 direct_documents:docs.filter(x=>x.direct).length,
 ce_document_mean:ceMean,entropy_document_mean:entropyMean,net_document_mean:ceMean+entropyMean,
 ce_document_sum:ceMean*batch.documents,entropy_document_sum:entropyMean*batch.documents,
 net_document_sum:(ceMean+entropyMean)*batch.documents};}
const tables={unknown:{},gold:{}};const paired=[];
for(let i=0;i<pre.batches.length;i++){
 const a=pre.batches[i],b=current.batches[i];if(a.batch_sha256!==b.batch_sha256||a.documents!==b.documents||a.tokens!==b.tokens)throw Error('Batch identity mismatch '+i);
 paired.push({batch:i,native_batch_index:a.native_batch_index,documents:a.documents,tokens:a.tokens,batch_sha256:a.batch_sha256,
  pre:{unknown:metrics(a,'unknown'),gold:metrics(a,'gold')},current:{unknown:metrics(b,'unknown'),gold:metrics(b,'gold')}});
}
for(const group of ['unknown','gold'])for(const metric of Object.keys(paired[0].pre[group])){
 const eligible=paired.filter(x=>x.pre[group][metric]!==null&&x.current[group][metric]!==null);
 if(eligible.length<2)throw Error('Fewer than two paired batches for '+group+'/'+metric);
 const a=eligible.map(x=>x.pre[group][metric]),b=eligible.map(x=>x.current[group][metric]);
 tables[group][metric]={pre:summary(a),current:summary(b),paired_change:summary(b.map((x,i)=>x-a[i])),
  not_applicable_batches:paired.filter(x=>!eligible.includes(x)).map(x=>({batch:x.batch,reason:'no slots in this annotation group; forward/backward retained, per-slot rate undefined'}))};}
const fingerprint=async name=>createHash('sha256').update(await readFile(directory+'/'+name)).digest('hex');
if(await fingerprint('cohort-shaped.json')!==pre.cohort_sha256)throw Error('Frozen projected cohort bytes changed');
const spread=tables.unknown.q_entropy_per_slot.paired_change;
const result={kind:'read-only completion-target diagnostic',date:'2026-11-17',checkpoints:{pre:{step:pre.checkpoint_step,model_sha256:pre.model_sha256,manifest_sha256:pre.manifest_sha256},current:{step:current.checkpoint_step,model_sha256:current.model_sha256,manifest_sha256:current.manifest_sha256}},
 normalization:{comparison:'All ten identical batch/document pairs retained; normalize within each batch before averaging batches equally. Raw sums and document counts are preserved.',
  document_sums:'q_entropy_document_sum is the sum of actual per-document marginal surprisals. Per-document values divide by that batch document count. Objective document sums undo only the existing logical-document mean.',
  production_telemetry:'Deployed production_loop.rs361-386 passes the full accumulated examples vector to every physical microbatch. production_triplet.rs910/1130-1136 divides completion_entropy/CE by that logical count; production_query.rs66 reports unchanged values. Those logged scalar fields are already logical-document means.'},
 targets_spread:spread.ci95[0]>0,
 spread_evidence:{criterion:'Current minus pre unknown marginal entropy per slot has a paired95% batch-bootstrap interval entirely above zero; this demonstrates broader detached targets, not a causal training loop.',
  entropy_change:spread,empty_share_change:tables.unknown.empty_share.paired_change,
  relation_share_change:tables.unknown.relation_share.paired_change,ce_gradient_change:tables.unknown.ce_gradient_l2.paired_change},
 cohort_sha256:pre.cohort_sha256,batches:paired,summary:tables,uncertainty:{method:'paired percentile bootstrap over the same ten training batches, 20000 resamples, seed20261117',summary:'Equal weight to all ten batch pairs after within-batch document/slot normalization; gradient norms are logical-batch norms. Raw sums remain available separately.',limitations:'Batch and one-completion-draw variation only, not checkpoint or training-seed uncertainty. Shape-selected batches are not an unbiased training-stream sample.'},
 cohort_selection:{description:cohort.selection,native_selection_sha256:cohort.native_selection_sha256,
  shapes:cohort.batches.map(({records,...shape})=>shape)},
 semantics:{ce:'K12 direct-completion CE, importance weight2/direct documents; gold also includes own observed CE. Per-slot values undo only the logical-document mean and divide by all group slots in the batch.',entropy:'Signed production log q term, direct importance weight2, no K multiplier. CE/entropy attribution uses the chain order completed labelled slots first, then unlabelled slots conditional on them. Net equals CE plus signed entropy.',q_entropy:'Unbiased one-draw Monte Carlo marginal entropy H(U|B) or H(G|B), integrating the other group. B is the observed gold union event. q_chain_entropy_per_slot separately records the additive chain attribution; marginal entropies need not add because the circuit couples the groups. Divide joint group entropy by its slot count, not a sum of independent slot entropies.',empty_share:'Exact unlabelled relation EMPTY marginal conditional on all observed gold events, integrating shared document root. Gold relation labels are fixed by the supplied event.',gradient:'L2 of accumulated unclipped CE adjoints for model.denoiser only; encoder/source prior/definition projection excluded. Entropy is untracked in actual production: exact zero adjoints, not a norm estimated from a backward call.'},
 verdict:{entropy_reward_outweighs_ce_current:false,entropy_reward_outweighs_ce_pre:false,explanation:'No. The completion entropy term is detached and contributes exactly zero relation-head gradient at both checkpoints. A self-training effect through detached completion targets is separate; changes in q entropy and EMPTY mass are measured here, not proof of a causal training loop.'},
 safety:{no_gradient_update:true,no_optimizer_constructed:pre.no_optimizer_constructed&&current.no_optimizer_constructed,production_checkpoint_bytes_unchanged:true,restoration:restored},
 runtime,
 prior_attempts:[
  {outcome:'Initial hard-linked-target build stopped; isolated reflink target substituted. Production executable matched its deployment SHA256.',record:'experiments/results/completion-loop-20261117-build-integrity.json'},
  {outcome:'Diagnostic native-label adapter failed before any objective; replaced with the production native_label_indices function.',
   pre_log_sha256:await fingerprint('failed-native-label-adapter/pre.log'),final_service_state:await read('failed-native-label-adapter/restored.json')},
  {outcome:'Corrected executable initially refused an existing H041 runner.lock before GPU work; no overlapping process was launched.'},
  {outcome:'Initial20-minute baseline process timed out after nine complete batches. Partial files preserved; all ten batches rerun with the unchanged executable after the current arm.',
   pre_log_sha256:await fingerprint('failed-initial-time-limit/pre.log'),final_service_state:await read('failed-initial-time-limit/restored.json')}],
 raw:{remote_directory:directory,pre_sha256:await fingerprint('pre.json'),current_sha256:await fingerprint('current.json'),production_before_sha256:await fingerprint('production-before.json'),production_after_sha256:await fingerprint('production-after.json'),runtime_sha256:await fingerprint('runtime.json')}};
await writeFile(output,JSON.stringify(result,null,2)+'\n',{flag:'wx'});
for(const group of ['unknown','gold']){console.log(group);for(const metric of ['ce_per_slot','entropy_term_per_slot','net_per_slot','q_entropy_per_slot','empty_share','ce_gradient_l2','entropy_gradient_l2']){const row=tables[group][metric];console.log(metric,JSON.stringify({pre:row.pre,current:row.current,paired_change:row.paired_change}));}}
