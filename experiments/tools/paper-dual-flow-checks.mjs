import{readFile,writeFile}from'node:fs/promises';
import{randomUUID,createHash}from'node:crypto';
const source=new URL('./paper-dual-flow-reference.test.mjs',import.meta.url),output=new URL('../results/H036-reference-checks.json',import.meta.url);
const runId=randomUUID(),child=Bun.spawn([process.execPath,'test',source.pathname],{env:{...process.env,PAPER_DUAL_FLOW_RUN_ID:runId},stdout:'inherit',stderr:'inherit'});const code=await child.exited;
let receipt;try{receipt=JSON.parse(await readFile(output,'utf8'));}catch(error){receipt={entry:'H036',checks:[],overall:'FAIL',error:'Missing complete test receipt: '+String(error)};}
if(receipt.run_id!==runId)receipt={entry:'H036',run_id:runId,checks:['canonical_math','signed_derivative','tied_edges_aliases_empty_partial_supplied','identity_zero_alpha_zero_flow','reach','logspace_update','finite_step_non_equivalence_and_expansion','rational_four_state','coherent_supplied_pairs'].map(name=>({name,status:'NOT_RUN'})),overall:'FAIL',error:'Test process did not write the receipt for this invocation.'};
receipt.sources={};for(const path of['../ledger/H036-paper-dual-flow.json','paper-dual-flow-reference.mjs','paper-dual-flow-oracle.mjs','paper-dual-flow-reference.test.mjs','paper-dual-flow-checks.mjs'])receipt.sources[path]=createHash('sha256').update(new Uint8Array(await Bun.file(new URL(path,import.meta.url)).arrayBuffer())).digest('hex');
receipt.runtime={bun:Bun.version,platform:process.platform,arch:process.arch};
receipt.test_runner_exit_code=code;receipt.overall=code===0&&receipt.checks?.length===9&&receipt.checks.every(row=>row.status==='PASS')?'PASS':'FAIL';
await writeFile(output,JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));if(receipt.overall!=='PASS')process.exitCode=1;
