import{test,expect,afterAll}from'bun:test';
import{writeFile}from'node:fs/promises';
import{fixture,tuples,canonical,union,eventStatistics,conditionalFlows,logReach,update,logSum}from'./paper-dual-flow-reference.mjs';
import{enumerateConditional,rationalFourStateOracle,directUpdate}from'./paper-dual-flow-oracle.mjs';
import{createHash}from'node:crypto';
const inventory=['canonical_math','signed_derivative','tied_edges_aliases_empty_partial_supplied','identity_zero_alpha_zero_flow','reach','logspace_update','finite_step_non_equivalence_and_expansion','rational_four_state','coherent_supplied_pairs'];
const results={entry:'H036',run_id:process.env.PAPER_DUAL_FLOW_RUN_ID??null,tier:'FP64 CPU mathematical reference only',checks:inventory.map(name=>({name,status:'NOT_RUN'})),test_runner_exit_code:null,quality:'No model/device/runtime or quality conclusion.'};
const close=(a,b,tolerance)=>{if(!Number.isFinite(a)||!Number.isFinite(b)||Math.abs(a-b)>tolerance)throw Error(`${a} vs ${b}; tolerance ${tolerance}`);};
const all=()=>true, model=fixture(), blank=()=>Array(5).fill(null);
const c0=blank();c0[0]='positive';c0[1]='A';
const c1=blank(),a1=blank();a1[0]='positive';a1[3]='B';
const condition=union([[c0,c1]]),target=union([[blank(),a1]]);
function record(name,values){Object.assign(results.checks.find(row=>row.name===name),values);}
function check(id,title,body){test(title,()=>{const row=results.checks.find(x=>x.name===id);try{body();row.status='PASS';}catch(error){row.status='FAIL';row.error=error.stack??String(error);throw error;}});}
afterAll(async()=>{results.runtime={bun:Bun.version,platform:process.platform,arch:process.arch};results.sources={};for(const path of['../ledger/H036-paper-dual-flow.json','paper-dual-flow-reference.mjs','paper-dual-flow-oracle.mjs','paper-dual-flow-reference.test.mjs','paper-dual-flow-checks.mjs'])results.sources[path]=createHash('sha256').update(new Uint8Array(await Bun.file(new URL(path,import.meta.url)).arrayBuffer())).digest('hex');results.overall=results.checks.every(x=>x.status==='PASS')?'AWAITING_RUNNER':'FAIL';await writeFile(new URL('../results/H036-reference-checks.json',import.meta.url),JSON.stringify(results,null,2)+'\n');});
check('canonical_math','independent latent enumeration and forward/backward agree in both channels',()=>{
 let maximum=0,maximumMass=0,maximumComponent=0;for(const[event,c]of[[target,condition],[x=>x[1][0]===0,condition],[x=>x[0][0]===1&&canonical(x[0])[2]==='A',all]]){
  const a=enumerateConditional(model,event,c),b=conditionalFlows(model,event,c,'messages');
  for(const part of['numerator','denominator']){maximumMass=Math.max(maximumMass,Math.abs(a[part].mass-b[part].mass));close(a[part].mass,b[part].mass,2e-11);for(const key of['count','normalizer'])for(let k=0;k<6;k++){maximumComponent=Math.max(maximumComponent,Math.abs(a[part][key][k]-b[part][key][k]));close(a[part][key][k],b[part][key][k],2e-11);}}
  for(const key of['positive','negative'])for(let k=0;k<6;k++){expect(a[key][k]).toBeGreaterThanOrEqual(0);expect(b[key][k]).toBeGreaterThanOrEqual(0);const error=Math.abs(a[key][k]-b[key][k]);maximum=Math.max(maximum,error);close(a[key][k],b[key][k],2e-11);}close(a.logProbability,b.logProbability,2e-11);
 }record('canonical_math',{maximum_channel_error:maximum,maximum_absolute_mass_error:maximumMass,maximum_component_error:maximumComponent,tolerance:2e-11});
});
check('signed_derivative','signed derivative agrees with independent positive-coordinate perturbation',()=>{
 const flows=conditionalFlows(model,target,condition);let maximum=0;const h=1e-5;
 for(let k=0;k<6;k++){const plus=[...model.logWeights],minus=[...model.logWeights];plus[k]+=h;minus[k]-=h;const numerical=(conditionalFlows(fixture(plus),target,condition).logProbability-conditionalFlows(fixture(minus),target,condition).logProbability)/(2*h);const exact=flows.positive[k]-flows.negative[k],error=Math.abs(numerical-exact);maximum=Math.max(maximum,error);close(numerical,exact,2e-7*Math.max(1,Math.abs(exact)));}
 record('signed_derivative',{maximum_error:maximum,step:h,tolerance:2e-7});
});
check('tied_edges_aliases_empty_partial_supplied','four tied transition uses and canonical alias union are preserved',()=>{
 const stats=eventStatistics(model,condition,'paths');close(stats.count.slice(2).reduce((a,b)=>a+b,0),8,2e-11);close(stats.count[0]+stats.count[1],2,2e-11);
 const alternatives=[[c0,a1],[c0,a1],[c0,a1]],deduplicated=union(alternatives);const x=conditionalFlows(model,deduplicated,condition),y=conditionalFlows(model,target,condition);
 close(x.logProbability,y.logProbability,2e-11);for(let k=0;k<6;k++){close(x.positive[k],y.positive[k],2e-11);close(x.negative[k],y.negative[k],2e-11);}
 record('tied_edges_aliases_empty_partial_supplied',{transition_uses:8,initial_uses:2,physical_tuples_per_slot:tuples().length,duplicate_alternatives:3});
});
check('identity_zero_alpha_zero_flow','asserted semantic identity contributes exactly zero channels (not identity detection)',()=>{
 const flows=conditionalFlows(model,condition,condition,'messages',true);expect(flows.logProbability).toBe(0);expect(flows.positive).toEqual(Array(6).fill(0));expect(flows.negative).toEqual(Array(6).fill(0));
 const base=conditionalFlows(model,target,condition),logs=base.positive.map(Math.log),negative=base.negative.map(Math.log);expect(update(model.logWeights,logs,negative,0)).toEqual(model.logWeights);expect(update(model.logWeights,Array(6).fill(-Infinity),Array(6).fill(-Infinity))).toEqual(model.logWeights);
 record('identity_zero_alpha_zero_flow',{exact:true,scope:'Explicit identity metadata shortcut only, not production identity detection.'});
});
check('reach','base-chain reach counts every tied row visit once',()=>{
 const reach=logReach(model.logWeights).map(Math.exp);close(reach[0],1,1e-15);close(reach[2]+reach[4],4,4e-15);expect(reach[2]).toBe(reach[3]);expect(reach[4]).toBe(reach[5]);
 let d=model.logWeights.slice(0,2).map(Math.exp),rho=[0,0];const w=[model.logWeights.slice(2,4).map(Math.exp),model.logWeights.slice(4,6).map(Math.exp)];for(let e=0;e<4;e++){rho=rho.map((v,i)=>v+d[i]);d=[0,1].map(j=>d[0]*w[0][j]+d[1]*w[1][j]);}close(reach[2],rho[0],4e-15);close(reach[4],rho[1],4e-15);
 record('reach',{initial:reach[0],tied_transition_rows:[reach[2],reach[4]],total:reach[2]+reach[4]});
});
check('logspace_update','Eq9 stays finite positive in log coordinates without a floor',()=>{
 let maximum=0;const base=[Math.log(1e-300),Math.log(1-1e-300),Math.log(.2),Math.log(.8),Math.log(.7),Math.log(.3)],positive=[-690,0,-2,-3,-1,-4],negative=[-689,-1,-3,-1,-2,-3];
 for(const alpha of[1e-9,.05,1,100]){const out=update(base,positive,negative,alpha);expect(out.every(Number.isFinite)).toBe(true);for(const ids of[[0,1],[2,3],[4,5]]){const error=Math.abs(Math.exp(out[ids[0]])+Math.exp(out[ids[1]])-1);maximum=Math.max(maximum,error);close(error,0,4e-15);}}
 const zero=Array(6).fill(-Infinity);expect(update(base,zero,zero,.05,zero)).toEqual(base);expect(()=>update(base,positive,negative,.05,zero)).toThrow('unreachable');record('logspace_update',{smallest_initial_weight:1e-300,maximum_row_sum_error:maximum,tolerance:4e-15});
});
check('finite_step_non_equivalence_and_expansion','finite Eq9 distinguishes equal signed gradients and has first-order expansion',()=>{
 const p=[.6,.4,.5,.3,.4,.2],n=[.2,.3,.1,.2,.2,.1],logp=p.map(Math.log),logn=n.map(Math.log),offset=.8;
 const a=update(model.logWeights,logp,logn),b=update(model.logWeights,p.map(x=>Math.log(x+offset)),n.map(x=>Math.log(x+offset)));const difference=Math.max(...a.map((x,i)=>Math.abs(Math.exp(x)-Math.exp(b[i]))));expect(difference).toBeGreaterThan(1e-6);
 const rho=logReach(model.logWeights).map(Math.exp),omega=model.logWeights.map(Math.exp),g=p.map((x,i)=>(x-n[i])/rho[i]);let errors=[];
 for(const [actual,plus,minus]of[[a,p,n],[b,p.map(x=>x+offset),n.map(x=>x+offset)]]){const expected=directUpdate(model.logWeights,plus,minus,.05,rho);for(let i=0;i<6;i++)close(Math.exp(actual[i]),expected[i],4e-15);}
 for(const alpha of[1e-4,5e-5]){const actual=update(model.logWeights,logp,logn,alpha).map(Math.exp);let error=0;for(const ids of[[0,1],[2,3],[4,5]]){const sum=ids.reduce((s,i)=>s+g[i],0);for(const i of ids)error=Math.max(error,Math.abs(actual[i]-(omega[i]+alpha*(g[i]-omega[i]*sum))));}errors.push(error);}
 expect(errors[1]).toBeLessThan(errors[0]*.27);record('finite_step_non_equivalence_and_expansion',{same_signed_gradient_update_difference:difference,first_order_errors:errors,half_step_error_ratio:errors[1]/errors[0]});
});
check('rational_four_state','hand-derived four-state channels and finite Eq9 rational values',()=>{
 const oracle=rationalFourStateOracle();close(oracle.mass,81/512,2e-11);
 for(let i=0;i<4;i++)for(let j=0;j<4;j++){const k=4*i+j;const p=(i<2)===(j<2)?3/8:1/8;close(oracle.positive[k],i<2?(j<2?11/8:1/8):p,2e-11);close(oracle.negative[k],i<2?(j<2?9/8:3/8):p,2e-11);}
 for(let k=0;k<4;k++){close(oracle.initial_positive[k],k<2?3/4:1/4,2e-11);close(oracle.initial_negative[k],1/2,2e-11);}
 const positive=[...oracle.initial_positive,...oracle.positive],negative=[...oracle.initial_negative,...oracle.negative],rows=Array.from({length:5},(_,r)=>Array.from({length:4},(_,j)=>4*r+j));
 const actual=update(Array(20).fill(Math.log(.25)),positive.map(Math.log),negative.map(Math.log),.05,Array(20).fill(0),rows).map(Math.exp);
 let maximum=0;for(let i=0;i<4;i++)for(let j=0;j<4;j++){const expected=i<2?(j<2?2193/8404:2009/8404):.25;maximum=Math.max(maximum,Math.abs(actual[4+4*i+j]-expected));close(actual[4+4*i+j],expected,4e-15);}
 record('rational_four_state',{event_mass:oracle.mass,expected_mass:'81/512',maximum_update_error:maximum,expected_A_row:['2193/8404','2193/8404','2009/8404','2009/8404']});
});
check('coherent_supplied_pairs','supplied pair union excludes crossed pairs and EMPTY bypasses it',()=>{
 const aa=['positive','A','A',null,null],bb=['positive','B','B',null,null],empty=['EMPTY','inactive','inactive','inactive','inactive'];
 const supplied=union([[aa,blank()],[bb,blank()],[aa,blank()],[empty,blank()]]),manual=x=>x[0][0]===0||(x[0][1]<2)===(x[0][2]<2);
 expect(supplied([[1,0,2,0,0],[0,0,0,0,0]])).toBe(false);expect(supplied([[0,0,2,0,0],[0,0,0,0,0]])).toBe(true);
 const actual=conditionalFlows(model,target,supplied),expected=enumerateConditional(model,x=>x[1][0]===1&&x[1][3]===2,manual);let maximum=0;
 for(const key of['positive','negative'])for(let k=0;k<6;k++){const error=Math.abs(actual[key][k]-expected[key][k]);maximum=Math.max(maximum,error);close(actual[key][k],expected[key][k],2e-11);}close(actual.logProbability,expected.logProbability,2e-11);
 record('coherent_supplied_pairs',{maximum_channel_error:maximum,illegal_cross_pair_excluded:true,empty_bypasses_positive_pair:true,distinct_pair_alternatives:2,duplicate_deduplicated:true});
});
