import {createHash} from 'node:crypto';
import {createReadStream} from 'node:fs';
import {readFile} from 'node:fs/promises';
import {resolve} from 'node:path';
async function hash(path){const h=createHash('sha256');for await(const bytes of createReadStream(path))h.update(bytes);return h.digest('hex');}
const priorHashes=new Map();
function priorHash(path){if(!priorHashes.has(path))priorHashes.set(path,hash(path));return priorHashes.get(path);}
async function committed(root,commit,path){const p=Bun.spawn(['git','-C',root,'show',`${commit}:${path}`],{stdout:'pipe',stderr:'pipe'});const [text,error,code]=await Promise.all([new Response(p.stdout).text(),new Response(p.stderr).text(),p.exited]);if(code)throw Error(error);return text;}
function between(text,start,end){const a=text.indexOf(start);if(a<0)throw Error('Missing exact scenario opener');const b=text.indexOf(end,a+start.length);if(b<0)throw Error('Missing exact scenario closer');return text.slice(a+start.length,b);}
export async function verifyH037Attempt(attempt,{root,artifactRoot,plan,verifiedBuild,sources=Object.keys(attempt?.sources??{})}){
 if(attempt?.status!=='PASS'||attempt.counts?.passed!==1||attempt.counts.failed!==0||attempt.counts.ignored!==0)throw Error('Missing executed1/0/0 result '+attempt?.name);
 const planSha=await hash(resolve(root,'experiments/results/H037-check-plan.json'));
 if(attempt.buildReceiptSha256===verifiedBuild.sha256&&attempt.planSha256===planSha){
  for(const source of sources)if(attempt.sources?.[source]!==await hash(resolve(root,source)))throw Error('Current prerequisite source changed '+source);
  return{mode:'current_exact_build',execution_commit:attempt.buildCommit};
 }
 const reuse=plan.cpu_prior_reuse;
 if(!reuse||attempt.tier!=='cpu'||!reuse.names.includes(attempt.name)||attempt.buildCommit!==reuse.commit||attempt.buildReceiptSha256!==reuse.build_receipt_sha256||attempt.planSha256!==reuse.plan_sha256)throw Error('Unregistered prior execution '+attempt.name);
 const receiptPath=resolve(artifactRoot,'H037-before-io-build-receipt.json'),evidencePath=resolve(artifactRoot,'H037-before-io-amendment.json');
 if(await priorHash(receiptPath)!==reuse.build_receipt_sha256||await priorHash(evidencePath)!==reuse.evidence_sha256)throw Error('Original execution evidence changed');
 const prior=JSON.parse(await readFile(receiptPath,'utf8')),evidence=JSON.parse(await readFile(evidencePath,'utf8'));
 if(prior.source.commit!==reuse.commit||prior.source.tree!==reuse.tree||!evidence.attempts.some(x=>JSON.stringify(x)===JSON.stringify(attempt)))throw Error('Prior execution row is not preserved verbatim');
 const executable=prior.test_executables[attempt.package];
 if(!executable||executable.sha256!==attempt.executableSha256||await priorHash(resolve(artifactRoot,`prior-09a2dcc-${attempt.package}-tests`))!==executable.sha256)throw Error('Preserved original test executable changed');
 const oldMembers=new Map(prior.source.members.map(x=>[x.file,x.sha256])),newMembers=new Map(verifiedBuild.receipt.source.members.map(x=>[x.file,x.sha256]));
 for(const file of new Set([...oldMembers.keys(),...newMembers.keys()]))if(oldMembers.get(file)!==newMembers.get(file)&&!reuse.changed_members.includes(file))throw Error('Compiled production input changed '+file);
 const path='src/train/checkpoint_conversion_tests.rs',old=await committed(root,reuse.commit,path),now=await readFile(resolve(root,path),'utf8');
 const oldBody=between(old,'    for maximum in [false,true] {\n','\n    }\n}\n\n#[test]\nfn conversion_rejects_wrong_pin_identity');
 const newBody=between(now,'fn conversion_preserves_payloads_case(maximum:bool) {\n','\n}\n\n#[test]\nfn conversion_preserves_payloads_all_adam_moments');
 if(oldBody!==newBody)throw Error('Split migration scenario assertions changed');
 const oldSection=`#[test]\nfn conversion_preserves_payloads_all_adam_moments_local_times_and_full_width_progress() {\n    for maximum in [false,true] {\n${oldBody}\n    }\n}\n`;
 const newSection=`fn conversion_preserves_payloads_case(maximum:bool) {\n${oldBody}\n}\n\n#[test]\nfn conversion_preserves_payloads_all_adam_moments_local_times_and_full_width_progress() {\n    conversion_preserves_payloads_case(false);\n}\n\n#[test]\nfn conversion_preserves_payloads_maximum_adam_moments_local_times_and_full_width_progress() {\n    conversion_preserves_payloads_case(true);\n}\n`;
 if(!old.includes(oldSection)||old.replace(oldSection,newSection)!==now)throw Error('Migration test file differs beyond the exact reviewed harness split');
 return{mode:'reused_unchanged_primitive_execution',execution_commit:reuse.commit,execution_build_receipt_sha256:reuse.build_receipt_sha256,execution_evidence_sha256:reuse.evidence_sha256,execution_executable_sha256:attempt.executableSha256,current_admission_commit:verifiedBuild.receipt.source.commit,note:'Original execution identity retained; only migration test granularity and explicitly listed operational metadata changed. No current-binary execution is inferred.'};
}
