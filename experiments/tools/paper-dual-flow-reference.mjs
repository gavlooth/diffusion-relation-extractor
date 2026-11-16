// FP64 reference for the declared raw probability graph, not a model backend.
export const logAdd=(a,b)=>a===-Infinity?b:b===-Infinity?a:Math.max(a,b)+Math.log1p(Math.exp(-Math.abs(a-b)));
export const logSum=xs=>xs.reduce(logAdd,-Infinity);
const normalize=xs=>{const z=xs.reduce((a,b)=>a+b,0);return xs.map(x=>x/z);};
const softmax=xs=>{const m=Math.max(...xs);return normalize(xs.map(x=>Math.exp(x-m)));};
const zeros=()=>Array(6).fill(0);
export function fixture(logWeights=[Math.log(.63),Math.log(.37),Math.log(.79),Math.log(.21),Math.log(.34),Math.log(.66)]){
 const slots=Array.from({length:2},(_,q)=>Array.from({length:2},(_,z)=>{
  const initial=softmax(logWeights.slice(0,2).map((w,k)=>w+.31*(z?1:-1)*(k?1:-1)+.07*q*k));
  const transition=Array.from({length:2},(_,i)=>softmax(logWeights.slice(2+2*i,4+2*i).map((w,j)=>w+.23*(z?1:-1)*(i===j?1:-1)+.05*q*j)));
  const leaves=Array.from({length:5},(_,f)=>Array.from({length:2},(_,k)=>softmax(Array.from({length:f===0?2:3},(_,v)=>.19*(f+1)*(k?1:-1)*(v-1)+.13*(q+1)*(v===k?1:-1)))));
  return {initial,transition,leaves};
 }));return{logWeights,slots,root:[.41,.59]};
}
export function tuples(){let rows=[[]];for(let f=0;f<5;f++)rows=rows.flatMap(row=>Array.from({length:f===0?2:3},(_,v)=>[...row,v]));return rows;}
export function canonical(tuple){return tuple[0]===0?['EMPTY','inactive','inactive','inactive','inactive']:['positive',...tuple.slice(1).map(v=>v<2?'A':'B')];}
export function union(alternatives){const unique=[...new Map(alternatives.map(x=>[JSON.stringify(x),x])).values()];return assignment=>unique.some(event=>event.every((slot,q)=>slot.every((value,f)=>value===null||value===canonical(assignment[q])[f])));}
function posteriorFromPaths(model,tuple){const out={p:0,count:zeros(),normalizer:zeros()};for(let bits=0;bits<32;bits++){
 const h=Array.from({length:5},(_,i)=>(bits>>i)&1);let p=model.initial[h[0]];for(let f=0;f<5;f++){p*=model.leaves[f][h[f]][tuple[f]];if(f)p*=model.transition[h[f-1]][h[f]];}
 const count=zeros(),normalizer=zeros();count[h[0]]=1;for(let k=0;k<2;k++)normalizer[k]=model.initial[k];
 for(let e=0;e<4;e++){count[2+2*h[e]+h[e+1]]++;for(let j=0;j<2;j++)normalizer[2+2*h[e]+j]+=model.transition[h[e]][j];}
 out.p+=p;for(let k=0;k<6;k++){out.count[k]+=p*count[k];out.normalizer[k]+=p*normalizer[k];}
 }for(let k=0;k<6;k++){out.count[k]/=out.p;out.normalizer[k]/=out.p;}return out;
}
function posteriorFromMessages(model,tuple){const fwd=[],back=Array(5);fwd[0]=model.initial.map((v,k)=>v*model.leaves[0][k][tuple[0]]);
 for(let f=1;f<5;f++)fwd[f]=[0,1].map(j=>model.leaves[f][j][tuple[f]]*(fwd[f-1][0]*model.transition[0][j]+fwd[f-1][1]*model.transition[1][j]));
 back[4]=[1,1];for(let f=3;f>=0;f--)back[f]=[0,1].map(i=>[0,1].reduce((s,j)=>s+model.transition[i][j]*model.leaves[f+1][j][tuple[f+1]]*back[f+1][j],0));
 const p=fwd[4][0]+fwd[4][1],count=zeros(),normalizer=zeros();for(let k=0;k<2;k++){count[k]=fwd[0][k]*back[0][k]/p;normalizer[k]=model.initial[k];}
 for(let e=0;e<4;e++)for(let i=0;i<2;i++)for(let j=0;j<2;j++){const index=2+2*i+j;count[index]+=fwd[e][i]*model.transition[i][j]*model.leaves[e+1][j][tuple[e+1]]*back[e+1][j]/p;normalizer[index]+=fwd[e][i]*back[e][i]/p*model.transition[i][j];}
 return{p,count,normalizer};
}
export function eventStatistics(model,event,method='messages'){
 const values=tuples(),evaluate=method==='paths'?posteriorFromPaths:posteriorFromMessages;
 const table=model.slots.map(slot=>slot.map(context=>values.map(tuple=>evaluate(context,tuple))));
 const out={mass:0,count:zeros(),normalizer:zeros()};for(let z=0;z<2;z++)for(let a=0;a<values.length;a++)for(let b=0;b<values.length;b++){
  if(!event([values[a],values[b]]))continue;const x=table[0][z][a],y=table[1][z][b],p=model.root[z]*x.p*y.p;out.mass+=p;
  for(let k=0;k<6;k++){out.count[k]+=p*(x.count[k]+y.count[k]);out.normalizer[k]+=p*(x.normalizer[k]+y.normalizer[k]);}
 }if(!(out.mass>0))throw Error('Impossible conditioning/event');for(let k=0;k<6;k++){out.count[k]/=out.mass;out.normalizer[k]/=out.mass;}return out;
}
export function conditionalFlows(model,event,condition=()=>true,method='messages',identity=false){
 const den=eventStatistics(model,condition,method);if(identity)return{logProbability:0,positive:zeros(),negative:zeros(),denominator:den};
 const num=eventStatistics(model,x=>condition(x)&&event(x),method);
 return{logProbability:Math.log(num.mass)-Math.log(den.mass),positive:num.count.map((v,k)=>v+den.normalizer[k]),negative:den.count.map((v,k)=>v+num.normalizer[k]),numerator:num,denominator:den};
}
export function logReach(logWeights){let d=logWeights.slice(0,2),rho=[-Infinity,-Infinity];for(let e=0;e<4;e++){rho=rho.map((v,i)=>logAdd(v,d[i]));if(e<3)d=[0,1].map(j=>logSum([0,1].map(i=>d[i]+logWeights[2+2*i+j])));}return[0,0,rho[0],rho[0],rho[1],rho[1]];}
export function update(logWeights,positive,negative,alpha=.05,reach=logReach(logWeights),rows=[[0,1],[2,3],[4,5]]){
 if(!Number.isFinite(alpha)||alpha<0)throw Error('Invalid alpha');if(alpha===0)return [...logWeights];const out=[...logWeights];
 for(const indices of rows){
  if(indices.every(i=>positive[i]===-Infinity&&negative[i]===-Infinity))continue;
  if(indices.some(i=>reach[i]===-Infinity))throw Error('Nonzero flow at unreachable row');
  const row=indices.map(i=>{if(!Number.isFinite(logWeights[i])||Number.isNaN(positive[i])||Number.isNaN(negative[i])||positive[i]===Infinity||negative[i]===Infinity)throw Error('Invalid log weight/flow');const scale=Math.log(alpha)-reach[i];return logWeights[i]+logAdd(logWeights[i],scale+positive[i])-logAdd(logWeights[i],scale+negative[i]);});
  const z=logSum(row);indices.forEach((i,j)=>out[i]=row[j]-z);
 }return out;
}
