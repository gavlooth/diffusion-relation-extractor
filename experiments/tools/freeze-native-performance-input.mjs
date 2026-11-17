// Copy the saved native batch state without rounding JSON numeric literals.
// Usage: bun freeze-native-performance-input.mjs SOURCE_RUN NEW_ROOT EXPERIMENT
import {open,mkdir,readdir,writeFile,stat,lstat} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {join} from 'node:path';
const [source,root,experiment]=process.argv.slice(2);
if(!source?.startsWith('/')||!root?.startsWith('/')||!experiment)throw Error('Absolute source run, new root and experiment required');
const input=join(root,'input-run'),bundle=join(input,'latest');
await mkdir(root);await mkdir(input);await mkdir(bundle);
const hash=b=>createHash('sha256').update(b).digest('hex');
const handles=new Map();
for(const name of await readdir(join(source,'latest'))){const path=join(source,'latest',name);if(!(await lstat(path)).isFile())throw Error('Nonregular source member');handles.set(name,await open(path,'r'));}
const sourceMembers={};
try{for(const[name,handle]of handles){const bytes=await handle.readFile();sourceMembers[name]={sha256:hash(bytes),bytes:bytes.length};await writeFile(join(bundle,name),bytes,{flag:'wx'});}}
finally{for(const h of handles.values())await h.close();}
class NumberLiteral{constructor(raw){this.raw=raw;}}
const parse=text=>JSON.parse(text,(_key,value,context)=>typeof value==='number'?new NumberLiteral(context.source):value);
function encode(value){if(value instanceof NumberLiteral)return value.raw;if(Array.isArray(value))return '['+value.map(encode).join(',')+']';if(value&&typeof value==='object')return '{'+Object.entries(value).map(([k,v])=>JSON.stringify(k)+':'+encode(v)).join(',')+'}';return JSON.stringify(value);}
const manifest=parse(await Bun.file(join(bundle,'manifest.json')).text());
for(const entry of manifest.files)if(sourceMembers[entry.file]?.sha256!==entry.sha256)throw Error('Mixed/incomplete source generation: '+entry.file);
const changedPaths=[];
function relocate(value,path){if(value instanceof NumberLiteral)return value;if(typeof value==='string'&&(value===source||value.startsWith(source+'/'))){changedPaths.push(path);return input+value.slice(source.length);}if(Array.isArray(value))return value.map((v,i)=>relocate(v,path+'/'+i));if(value&&typeof value==='object')for(const[k,v]of Object.entries(value))value[k]=relocate(v,path+'/'+k);return value;}
for(const name of ['resume.json','config.json','tokenizer.json']){const value=parse(await Bun.file(join(bundle,name)).text()),before=changedPaths.length;relocate(value,name);if(changedPaths.length!==before)await writeFile(join(bundle,name),encode(value)+'\n');}
const normalizedMembers={};
for(const name of handles.keys()){if(name==='manifest.json')continue;const bytes=await Bun.file(join(bundle,name)).arrayBuffer();normalizedMembers[name]={sha256:hash(Buffer.from(bytes)),bytes:bytes.byteLength};}
for(const entry of manifest.files){entry.sha256=normalizedMembers[entry.file].sha256;if('bytes'in entry)entry.bytes=new NumberLiteral(String(normalizedMembers[entry.file].bytes));}
await writeFile(join(bundle,'manifest.json'),encode(manifest)+'\n');
normalizedMembers['manifest.json']={sha256:hash(Buffer.from(await Bun.file(join(bundle,'manifest.json')).arrayBuffer())),bytes:(await stat(join(bundle,'manifest.json'))).size};
let journal=null;
try{const bytes=await Bun.file(join(source,'allocation-recovery.json')).arrayBuffer();await writeFile(join(input,'allocation-recovery.json'),Buffer.from(bytes),{flag:'wx'});journal={sha256:hash(Buffer.from(bytes)),bytes:bytes.byteLength};}catch(e){if(e.code!=='ENOENT')throw e;}
const resume=parse(await Bun.file(join(bundle,'resume.json')).text());
if(resume.recorded_options.output!==input||resume.loader.config.allocation_recovery!==join(input,'allocation-recovery.json')||resume.loader.config.tokenizer_config!==join(bundle,'tokenizer.json'))throw Error('Incomplete managed relocation');
const receipt={experiment,kind:'diagnostic_input_not_rollback_or_deployment_source',source_run:source,input_run:input,source_cursor_literal:resume.next_step.raw,source_members:sourceMembers,normalized_members:normalizedMembers,changed_json_paths:changedPaths,journal,created_utc:new Date().toISOString(),numeric_policy:'Original JSON number tokens retained byte-exact; only managed source-run paths and copied manifest digests change. Native restore independently verifies source data.'};
await writeFile(join(root,'input-receipt.json'),encode(receipt)+'\n',{flag:'wx'});
console.log(JSON.stringify({input:bundle,source_cursor_literal:resume.next_step.raw,manifest:normalizedMembers['manifest.json'],journal}));
