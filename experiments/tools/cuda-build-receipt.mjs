import{createHash}from'node:crypto';import{createReadStream}from'node:fs';import{readFile,writeFile,lstat,realpath}from'node:fs/promises';import{resolve,isAbsolute}from'node:path';
async function hash(path){const h=createHash('sha256');for await(const bytes of createReadStream(path))h.update(bytes);return h.digest('hex');}
async function git(root,args){const p=Bun.spawn(['git','-C',root,...args],{stdout:'pipe',stderr:'pipe'});const[out,err,code]=await Promise.all([new Response(p.stdout).text(),new Response(p.stderr).text(),p.exited]);if(code)throw Error(err);return out.trimEnd();}
async function inventory(root){
 const records=(await git(root,['ls-tree','-rz','HEAD'])).split('\0').filter(Boolean),members=[];
 for(const record of records){
  const match=record.match(/^\d+ blob ([0-9a-f]{40})\t(.+)$/s);if(!match)throw Error('Expected committed regular blob '+record);
  const[,blob_id,file]=match,path=resolve(root,file),info=await lstat(path);
  if(!info.isFile()||await realpath(path)!==path)throw Error('Expected direct committed source file '+file);
  const content=createHash('sha256'),gitBlob=createHash('sha1').update(`blob ${info.size}\0`);
  for await(const bytes of createReadStream(path)){content.update(bytes);gitBlob.update(bytes);}
  if(gitBlob.digest('hex')!==blob_id)throw Error('Source bytes differ from immutable committed blob '+file);
  members.push({file,blob_id,sha256:content.digest('hex')});
 }return members;
}
function parseArtifacts(text){const rows=text.split('\n').flatMap(line=>{try{return[JSON.parse(line)];}catch{return[];}});if(rows.filter(x=>x.reason==='build-finished').length!==1||!rows.find(x=>x.reason==='build-finished')?.success)throw Error('Cargo inventory lacks one successful build-finished');if(!rows.some(x=>x.reason==='compiler-artifact'&&x.target?.name==='dre_core'&&x.features?.includes('cuda')))throw Error('Cargo inventory lacks CUDA core feature');const tests={};for(const[pkg,name]of[['diffusion-relation-extractor','diffusion_relation_extractor'],['dre-relations','dre_relations'],['dre-attention','dre_attention'],['burn-cubecl-fusion','burn_cubecl_fusion']]){const matches=rows.filter(x=>x.reason==='compiler-artifact'&&x.target?.name===name&&x.profile?.test&&x.executable);if(matches.length!==1)throw Error('Expected exactly one test executable '+pkg);tests[pkg]=matches[0].executable;}return tests;}
const buildCommand=['cargo','build','--locked','--release','--features','cuda','-j','5','--bin','prod_train','--bin','extract','--bin','migrate_soft_diffusion','--bin','convert_bundle','--bin','eval_modes'];
const testCommand=['cargo','test','--locked','--release','--features','cuda','-j','5','-p','diffusion-relation-extractor','-p','dre-relations','-p','dre-attention','-p','burn-cubecl-fusion','--lib','--no-run','--message-format=json'];
export async function verifyCudaBuildReceipt(receiptPath,root,compilerArtifacts){
 if(!isAbsolute(receiptPath)||!isAbsolute(compilerArtifacts))throw Error('Absolute build receipt/artifact paths required');root=await realpath(root);const bytes=await readFile(receiptPath),receipt=JSON.parse(bytes);
 if(receipt.format!=='dre-release-cuda-build-1'||receipt.source?.root!==root||receipt.source.commit!==await git(root,['rev-parse','HEAD'])||receipt.source.tree!==await git(root,['rev-parse','HEAD^{tree}']))throw Error('Build receipt is not for current exact committed tree');
 if(JSON.stringify(receipt.commands?.map(x=>x.command))!==JSON.stringify([buildCommand,testCommand])||receipt.commands.some(x=>x.code!==0||x.cwd!==resolve(root,'rust')))throw Error('Build receipt lacks successful observed commands');
 if(receipt.compiler_artifacts?.path!==compilerArtifacts||receipt.compiler_artifacts.sha256!==await hash(compilerArtifacts))throw Error('Compiler artifact inventory changed');
 const expected=await inventory(root);if(JSON.stringify(receipt.source.members)!==JSON.stringify(expected))throw Error('Current committed source inventory differs from build receipt');
 const tests=parseArtifacts(await readFile(compilerArtifacts,'utf8'));for(const[pkg,path]of Object.entries(tests)){const row=receipt.test_executables?.[pkg];if(row?.path!==path||row.sha256!==await hash(path))throw Error('Test binary differs from successful build '+pkg);}
 for(const name of['prod_train','extract','migrate_soft_diffusion','convert_bundle','eval_modes']){const row=receipt.binaries?.[name];if(!row||!isAbsolute(row.path)||row.sha256!==await hash(row.path))throw Error('Public binary differs from successful build '+name);}
 if(receipt.log?.sha256!==await hash(receipt.log.path))throw Error('Completed build log changed');const log=await readFile(receipt.log.path,'utf8');if(!log.includes('COMMIT='+receipt.source.commit)||!log.includes('TREE='+receipt.source.tree)||!/^BUILD_EXIT=0$/m.test(log)||!/^TEST_EXIT=0$/m.test(log)||!/^FINISH=/m.test(log))throw Error('Build log lacks successful exact-source completion');
 return{receipt,sha256:createHash('sha256').update(bytes).digest('hex')};
}
if(import.meta.main){
 const[mode,source,compilerArtifacts,logPath,target,output]=process.argv.slice(2);if(mode!=='write'||[source,compilerArtifacts,logPath,target,output].some(x=>!x||!isAbsolute(x)))throw Error('Usage: cuda-build-receipt.mjs write SOURCE CARGO_JSON COMPLETED_LOG TARGET OUTPUT');
 const root=await realpath(source),commit=await git(root,['rev-parse','HEAD']),tree=await git(root,['rev-parse','HEAD^{tree}']),log=await readFile(logPath,'utf8');if(!log.includes('COMMIT='+commit)||!log.includes('TREE='+tree)||!/^BUILD_EXIT=0$/m.test(log)||!/^TEST_EXIT=0$/m.test(log)||!/^FINISH=/m.test(log))throw Error('Observed build/test successful completion required');
 const tests=parseArtifacts(await readFile(compilerArtifacts,'utf8')),test_executables={},binaries={};for(const[pkg,path]of Object.entries(tests))test_executables[pkg]={path,sha256:await hash(path)};for(const name of['prod_train','extract','migrate_soft_diffusion','convert_bundle','eval_modes']){const path=resolve(target,'release',name);binaries[name]={path,sha256:await hash(path)};}
 const receipt={format:'dre-release-cuda-build-1',source:{root,commit,tree,members:await inventory(root)},commands:[{command:buildCommand,cwd:resolve(root,'rust'),code:0},{command:testCommand,cwd:resolve(root,'rust'),code:0}],compiler_artifacts:{path:compilerArtifacts,sha256:await hash(compilerArtifacts)},test_executables,binaries,log:{path:logPath,sha256:await hash(logPath)},note:'Receipt joins observed successful operator commands, exact committed inputs and produced executable identities; it is not a model test or cryptographic proof of source-to-weights provenance.'};await writeFile(output,JSON.stringify(receipt,null,2)+'\n');await verifyCudaBuildReceipt(output,root,compilerArtifacts);
}
