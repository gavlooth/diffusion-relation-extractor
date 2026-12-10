import {createHash} from 'node:crypto';
import {createReadStream} from 'node:fs';
import {readFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {registeredSourceName,registeredSourcePath} from './registered-source-path.mjs';
async function hash(path){const h=createHash('sha256');for await(const bytes of createReadStream(path))h.update(bytes);return h.digest('hex');}
const priorHashes=new Map();
function priorHash(path){if(!priorHashes.has(path))priorHashes.set(path,hash(path));return priorHashes.get(path);}
async function committed(root,commit,path){const p=Bun.spawn(['git','-C',root,'show',`${commit}:${path}`],{stdout:'pipe',stderr:'pipe'});const [text,error,code]=await Promise.all([new Response(p.stdout).text(),new Response(p.stderr).text(),p.exited]);if(code)throw Error(error);return text;}
function between(text,start,end){const a=text.indexOf(start);if(a<0)throw Error('Missing exact scenario opener');const b=text.indexOf(end,a+start.length);if(b<0)throw Error('Missing exact scenario closer');return text.slice(a+start.length,b);}
function withoutCudaWriters(text){
 for(const[name,end]of [['group_kernel','\n#[cube(launch,address_type="dynamic")]\nfn scatter_kernel'],['scatter_kernel','\n#[cube]\nfn read_pair'],['cavity_kernel','\n#[cube]\nfn expected'],['input_kernel','\n#[cube(launch,address_type="dynamic")]\nfn edge_kernel'],['edge_kernel','\nfn dispatch(']]){
  const start=text.indexOf(`fn ${name}(`),stop=text.indexOf(end,start);if(start<0||stop<0)throw Error('Missing CUDA writer boundary '+name);
  text=text.slice(0,start)+`fn ${name}<CUDA writer>`+text.slice(stop);
 }return text;
}
function leafFixtureParameters(text){
 const helper=`    fn log_weights<const D:usize>(values:&[f64],shape:[usize;D],device:&Device)->Tensor<D> {
        // Parameters start as independent leaves, not the normalization graph
        // used to calculate their numeric fixture values.
        let mut normalized=Vec::with_capacity(values.len());
        for row in values.chunks_exact(shape[D-1]) {
            let maximum=row.iter().copied().fold(f64::NEG_INFINITY,f64::max);
            let total=row.iter().map(|value|(*value-maximum).exp()).sum::<f64>().ln();
            normalized.extend(row.iter().map(|value|(*value-maximum-total) as f32));
        }
        float(normalized,shape,device).require_grad()
    }
`;
 let count=0;const converted=text.replace(/Param::from_tensor\(LogValue::from_tensor\(tensor\(([\s\S]*?)\)\)\.normalized\([01]\)\.value\(\)\)/g,(_all,args)=>{count++;return `Param::from_tensor(log_weights(${args}))`;});
 if(count!==8)throw Error('Expected exactly eight migrated fixture parameter constructors');
 return converted.replace('    fn full_relation_domain(',helper+'    fn full_relation_domain(');
}
export async function verifyH037Attempt(attempt,{root,artifactRoot,plan,verifiedBuild,sources=Object.keys(attempt?.sources??{})}){
 if(attempt?.status!=='PASS'||attempt.counts?.passed!==1||attempt.counts.failed!==0||attempt.counts.ignored!==0)throw Error('Missing executed1/0/0 result '+attempt?.name);
 const planSha=await hash(resolve(root,'experiments/results/H037-check-plan.json'));
 if(attempt.buildReceiptSha256===verifiedBuild.sha256&&attempt.planSha256===planSha){
  for(const source of sources)if(attempt.sources?.[source]!==await hash(registeredSourcePath(root,source)))throw Error('Current prerequisite source changed '+source);
  return{mode:'current_exact_build',execution_commit:attempt.buildCommit};
 }
 const reuse=[plan.cpu_prior_reuse,plan.cpu_recent_reuse,plan.gpu_prior_reuse,plan.gpu_recent_reuse].find(x=>x&&x.names.includes(attempt.name)&&x.commit===attempt.buildCommit);
 if(!reuse||attempt.tier!==(reuse.tier??'cpu')||attempt.buildReceiptSha256!==reuse.build_receipt_sha256||attempt.planSha256!==reuse.plan_sha256)throw Error('Unregistered prior execution '+attempt.name);
 const receiptPath=resolve(artifactRoot,reuse.receipt_file??'H037-before-io-build-receipt.json'),evidencePath=resolve(artifactRoot,reuse.evidence_file??'H037-before-io-amendment.json');
 if(await priorHash(receiptPath)!==reuse.build_receipt_sha256||await priorHash(evidencePath)!==reuse.evidence_sha256)throw Error('Original execution evidence changed');
 const prior=JSON.parse(await readFile(receiptPath,'utf8')),evidence=JSON.parse(await readFile(evidencePath,'utf8'));
 if(prior.source.commit!==reuse.commit||prior.source.tree!==reuse.tree||!evidence.attempts.some(x=>JSON.stringify(x)===JSON.stringify(attempt)))throw Error('Prior execution row is not preserved verbatim');
 const executable=prior.test_executables[attempt.package];
 if(!executable||executable.sha256!==attempt.executableSha256||await priorHash(resolve(artifactRoot,`prior-${reuse.commit.slice(0,7)}-${attempt.package}-tests`))!==executable.sha256)throw Error('Preserved original test executable changed');
 const oldMembers=new Map(prior.source.members.map(x=>[x.file,x.sha256])),newMembers=new Map(verifiedBuild.receipt.source.members.map(x=>[registeredSourceName(x.file),x.sha256]));
 for(const file of new Set([...oldMembers.keys(),...newMembers.keys()]))if(oldMembers.get(file)!==newMembers.get(file)&&!(reuse.changed_members??plan.cpu_prior_reuse.changed_members).includes(file))throw Error('Compiled production input changed '+file);
 const path='src/train/checkpoint_conversion_tests.rs',old=await committed(root,reuse.commit,path),now=await readFile(registeredSourcePath(root,path),'utf8');
 if(old!==now){
 const oldBody=between(old,'    for maximum in [false,true] {\n','\n    }\n}\n\n#[test]\nfn conversion_rejects_wrong_pin_identity');
 const newBody=between(now,'fn conversion_preserves_payloads_case(maximum:bool) {\n','\n}\n\n#[test]\nfn conversion_preserves_payloads_all_adam_moments');
 if(oldBody!==newBody)throw Error('Split migration scenario assertions changed');
 const oldSection=`#[test]\nfn conversion_preserves_payloads_all_adam_moments_local_times_and_full_width_progress() {\n    for maximum in [false,true] {\n${oldBody}\n    }\n}\n`;
 const newSection=`fn conversion_preserves_payloads_case(maximum:bool) {\n${oldBody}\n}\n\n#[test]\nfn conversion_preserves_payloads_all_adam_moments_local_times_and_full_width_progress() {\n    conversion_preserves_payloads_case(false);\n}\n\n#[test]\nfn conversion_preserves_payloads_maximum_adam_moments_local_times_and_full_width_progress() {\n    conversion_preserves_payloads_case(true);\n}\n`;
 if(!old.includes(oldSection)||old.replace(oldSection,newSection)!==now)throw Error('Migration test file differs beyond the exact reviewed harness split');
 }
 const gpuPath='crates/dre-relations/src/circuit_logflow.rs',oldGpu=await committed(root,reuse.commit,gpuPath),nowGpu=await readFile(registeredSourcePath(root,gpuPath),'utf8');
 if(attempt.tier==='cpu'?withoutCudaWriters(oldGpu)!==withoutCudaWriters(nowGpu):oldGpu!==nowGpu)throw Error('Required kernel/CPU implementation changed outside reviewed scope');
 const testsPath='crates/dre-relations/src/circuit_logflow_tests.rs',oldTests=await committed(root,reuse.commit,testsPath),nowTests=await readFile(registeredSourcePath(root,testsPath),'utf8');
 const rootLine='    let mut f=fixture(&device);let root=f.prepared.root.clone().weighted(&[None,None,None,None,None],0);\n';
 const expectedTests=oldTests.replace(rootLine,'').replace('    for supplied in [false,true] {\n','    for supplied in [false,true] {\n    '+rootLine);
 if(oldTests!==nowTests&&expectedTests!==nowTests)throw Error('GPU fixture/oracle differs beyond fresh-forward graph lifetime repair');
 const jointPath='crates/dre-relations/src/joint_circuit.rs',oldJoint=await committed(root,reuse.commit,jointPath),nowJoint=await readFile(registeredSourcePath(root,jointPath),'utf8');
 if(oldJoint!==nowJoint&&leafFixtureParameters(oldJoint)!==nowJoint)throw Error('Circuit implementation/oracle differs beyond numeric fixture parameter leaves');
 return{mode:attempt.tier==='cpu'?'reused_unchanged_cpu_execution':'reused_identical_cuda_kernel_execution',execution_commit:reuse.commit,execution_build_receipt_sha256:reuse.build_receipt_sha256,execution_evidence_sha256:reuse.evidence_sha256,execution_executable_sha256:attempt.executableSha256,current_admission_commit:verifiedBuild.receipt.source.commit,note:'Original execution identity retained. Complete source proof restricts changes to reviewed test graph/granularity repair and metadata; reused CUDA evidence additionally requires byte-identical production kernels. No oracle change or current-binary execution inferred.'};
}
