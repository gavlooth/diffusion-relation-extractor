// Read-only diagnostics for four completed native replay sessions; never initializes a device.
// Usage: bun analyze-native-replay-differences.mjs ABSOLUTE_REPLAY_ROOT NEW_OUTPUT_DIR
import {openSync,closeSync,readSync,readFileSync,mkdirSync,writeFileSync,appendFileSync} from 'node:fs';
import {join,isAbsolute} from 'node:path';
import {endianness} from 'node:os';
const [root,output]=process.argv.slice(2);
if(!isAbsolute(root??'')||!isAbsolute(output??'')||endianness()!=='LE')throw Error('Absolute paths and a little-endian host required');
mkdirSync(output);
const plain=path=>JSON.parse(readFileSync(path,'utf8'));
class NumberLiteral{constructor(value,raw){this.value=value;this.raw=raw;}}
const precise=path=>JSON.parse(readFileSync(path,'utf8'),(_key,value,context)=>typeof value==='number'?new NumberLiteral(value,context.source):value);
const number=value=>value instanceof NumberLiteral?value.value:value;
const result={policy:'Saved-file diagnostics only; the original comparator FAIL and all tolerances remain unchanged',sections:[],gradient_norm:[],scalar_components:{compared_float_values:0,largest_other_error:null,other_scalars_within_tenfold_bound:[]}};
const checkpoint=section=>{result.sections.push(section);appendFileSync(join(output,'sections.jsonl'),JSON.stringify(section)+'\n');};
const tensorTolerance=5e-5,scalarTolerance=2e-5;
function scalar(a,b,location){
 if(a instanceof NumberLiteral&&b instanceof NumberLiteral){
  if(!/[.eE]/.test(a.raw)||!/[.eE]/.test(b.raw))return;
  result.scalar_components.compared_float_values++;
  const error=Math.abs(b.value-a.value);
  if(!location.endsWith('.gradient_norm')){
   const entry={location,reference:a.value,candidate:b.value,absolute_error:error,allowed_absolute_error:scalarTolerance,bound_fraction:error/scalarTolerance};
   if(!result.scalar_components.largest_other_error||error>result.scalar_components.largest_other_error.absolute_error)result.scalar_components.largest_other_error=entry;
   if(error>=scalarTolerance/10)result.scalar_components.other_scalars_within_tenfold_bound.push(entry);
  }
 }else if(Array.isArray(a)){for(let i=0;i<a.length;i++)scalar(a[i],b[i],`${location}[${i}]`);}
 else if(a&&typeof a==='object'){for(const key of Object.keys(a))scalar(a[key],b[key],`${location}.${key}`);}
}
const pairs=[];
for(const mode of ['verification','timed']){
 const a=precise(join(root,`baseline-${mode}`,'session.json')),b=precise(join(root,`candidate-${mode}`,'session.json'));
 for(let i=0;i<a.replays.length;i++){
  const ar=a.replays[i],br=b.replays[i],label=ar.label;
  pairs.push({mode,label,reference:ar.output,candidate:br.output});
  for(const key of ['loss','gradient_norm','learning_rate','denoising'])scalar(ar.metrics[key],br.metrics[key],`${mode}.${label}.metrics.${key}`);
  const an=number(ar.metrics.gradient_norm),bn=number(br.metrics.gradient_norm);
  result.gradient_norm.push({mode,label,reference:an,candidate:bn,absolute_error:Math.abs(bn-an),reference_f32_squared_sum:Math.fround(an*an),candidate_f32_squared_sum:Math.fround(bn*bn)});
 }
}
const before=plain(join(root,'baseline-verification','verification','after-clip.json'));
const after=plain(join(root,'candidate-verification','verification','after-clip.json'));
for(const key of ['gradient_norm','maximum_norm','neural_scale'])scalar(precise(join(root,'baseline-verification','verification','after-clip.json'))[key],precise(join(root,'candidate-verification','verification','after-clip.json'))[key],`verification.after-clip.${key}`);
result.clipping={maximum_norm:before.maximum_norm,verification_reference:before,verification_candidate:after};
for(const row of result.gradient_norm){row.reference_f64_clip_scale=before.maximum_norm/row.reference;row.candidate_f64_clip_scale=before.maximum_norm/row.candidate;row.reference_f32_clip_multiplier=Math.fround(row.reference_f64_clip_scale);row.candidate_f32_clip_multiplier=Math.fround(row.candidate_f64_clip_scale);}
const baselineNorms=result.gradient_norm.map(row=>row.reference),candidateNorms=result.gradient_norm.map(row=>row.candidate);
result.baseline_self_norm_range={minimum:Math.min(...baselineNorms),maximum:Math.max(...baselineNorms),difference:Math.max(...baselineNorms)-Math.min(...baselineNorms),bit_identical:false};
result.baseline_self_norm_range.bit_identical=result.baseline_self_norm_range.difference===0;
result.candidate_self_norm_range={minimum:Math.min(...candidateNorms),maximum:Math.max(...candidateNorms),difference:Math.max(...candidateNorms)-Math.min(...candidateNorms)};
checkpoint({kind:'scalar_components',...result.scalar_components,baseline_self_norm_range:result.baseline_self_norm_range,gradient_norm:result.gradient_norm});
const blockA=Buffer.allocUnsafe(4*1024*1024),blockB=Buffer.allocUnsafe(4*1024*1024);
function readExact(fd,buffer,length,position){let offset=0;while(offset<length){const n=readSync(fd,buffer,offset,length-offset,position+offset);if(!n)throw Error('Unexpected EOF');offset+=n;}}
function stats(){return {compared_values:0,largest_absolute_error:null,largest_bound_fraction:null};}
function scan(a,b,aOffset,bOffset,bytes,name,summary){
 summary.compared_values+=bytes/4;
 for(let cursor=0;cursor<bytes;cursor+=blockA.length){
  const size=Math.min(blockA.length,bytes-cursor);readExact(a,blockA,size,aOffset+cursor);readExact(b,blockB,size,bOffset+cursor);
  const av=new Float32Array(blockA.buffer,blockA.byteOffset,size/4),bv=new Float32Array(blockB.buffer,blockB.byteOffset,size/4);
  for(let i=0;i<av.length;i++){
   const reference=av[i],candidate=bv[i];if(!Number.isFinite(reference)||!Number.isFinite(candidate))throw Error('Nonfinite gradient/parameter');
   const error=Math.abs(candidate-reference),allowed=tensorTolerance*(1+Math.abs(reference)),fraction=error/allowed;
   if(!summary.largest_absolute_error||error>summary.largest_absolute_error.absolute_error)summary.largest_absolute_error={tensor:name,index:cursor/4+i,reference,candidate,absolute_error:error,allowed_absolute_error:allowed,bound_fraction:fraction};
   if(!summary.largest_bound_fraction||fraction>summary.largest_bound_fraction.bound_fraction)summary.largest_bound_fraction={tensor:name,index:cursor/4+i,reference,candidate,absolute_error:error,allowed_absolute_error:allowed,bound_fraction:fraction};
  }
 }
}
for(const stem of ['preclip-adjoints','clipped-adjoints']){
 const a=join(root,'baseline-verification','verification'),b=join(root,'candidate-verification','verification');
 const index=plain(join(a,stem+'.json')),aFd=openSync(join(a,stem+'.f32le'),'r'),bFd=openSync(join(b,stem+'.f32le'),'r'),summary=stats();
 try{for(const tensor of index.tensors)if(tensor.present)scan(aFd,bFd,tensor.byte_offset,tensor.byte_offset,tensor.byte_length,tensor.name,summary);}finally{closeSync(aFd);closeSync(bFd);}
 checkpoint({kind:stem,...summary});
}
// Decode the producer's CBOR metadata only; all tensor payloads remain streamed f32.
function cbor(buffer){
 let cursor=0;
 function uint(ai){if(ai<24)return ai;if(ai===24)return buffer[cursor++];if(ai===25){const x=buffer.readUInt16BE(cursor);cursor+=2;return x;}if(ai===26){const x=buffer.readUInt32BE(cursor);cursor+=4;return x;}if(ai===27){const x=buffer.readBigUInt64BE(cursor);cursor+=8;return x<=BigInt(Number.MAX_SAFE_INTEGER)?Number(x):x;}throw Error('Indefinite CBOR not emitted by this native writer');}
 function value(){
  const head=buffer[cursor++],major=head>>>5,ai=head&31;
  if(major===7){if(ai===20)return false;if(ai===21)return true;if(ai===22)return null;if(ai===26){const x=buffer.readFloatBE(cursor);cursor+=4;return x;}if(ai===27){const x=buffer.readDoubleBE(cursor);cursor+=8;return x;}throw Error('Unsupported native CBOR simple value');}
  const length=uint(ai);
  if(major===0)return length;if(major===1)return typeof length==='bigint'?-1n-length:-1-length;
  if(major===2||major===3){const start=cursor;cursor+=Number(length);return major===3?buffer.toString('utf8',start,cursor):buffer.subarray(start,cursor);}
  if(major===4)return Array.from({length:Number(length)},()=>value());
  if(major===5){const object=Object.create(null);for(let i=0;i<Number(length);i++){const key=value();object[key]=value();}return object;}
  throw Error('Unsupported native CBOR major type');
 }
 const metadata=value();if(cursor!==buffer.length)throw Error('Trailing native CBOR bytes');return metadata;
}
function pack(path){
 const fd=openSync(path,'r'),header=Buffer.alloc(10);readExact(fd,header,10,0);
 if(header.readUInt32LE(0)!==0x4255524e||header.readUInt16LE(4)!==1)throw Error('Unknown native BPK header');
 const length=header.readUInt32LE(6),metadata=Buffer.alloc(length);readExact(fd,metadata,length,10);
 return {fd,tensors:cbor(metadata).tensors,dataOffset:Math.ceil((10+length)/256)*256};
}
for(const pair of pairs){
 const ap=pack(join(pair.reference,'latest','model.bpk')),bp=pack(join(pair.candidate,'latest','model.bpk')),summary=stats();
 try{
  for(const [name,ad] of Object.entries(ap.tensors)){
   const bd=bp.tensors[name],bytes=ad.data_offsets[1]-ad.data_offsets[0];
   if(!bd||ad.dtype!=='F32'||bd.dtype!=='F32'||bytes!==bd.data_offsets[1]-bd.data_offsets[0]||bytes!==4*ad.shape.reduce((a,b)=>a*b,1))throw Error('Unexpected native f32 tensor descriptor');
   scan(ap.fd,bp.fd,ap.dataOffset+ad.data_offsets[0],bp.dataOffset+bd.data_offsets[0],bytes,name,summary);
  }
 }finally{closeSync(ap.fd);closeSync(bp.fd);}
 checkpoint({kind:'post-update-parameters',mode:pair.mode,label:pair.label,...summary});
}
result.analysis_source_sha256=new Bun.CryptoHasher('sha256').update(readFileSync(new URL(import.meta.url))).digest('hex');
writeFileSync(join(output,'report.json'),JSON.stringify(result,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify(result,null,2));
