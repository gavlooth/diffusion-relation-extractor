// FP64 reference only; no model or device backend.
export const logadd=(a,b)=>{
  if(a===-Infinity)return b;
  if(b===-Infinity)return a;
  const m=Math.max(a,b);return m+Math.log1p(Math.exp(-Math.abs(a-b)));
};
export function validatePartition(groups,count){
  if(!Number.isInteger(count)||count<1||!groups.length)throw Error('empty partition');
  const sizes=Array(count).fill(0);
  for(const group of groups){if(!Number.isInteger(group)||group<0||group>=count)throw Error('illegal group');sizes[group]++;}
  if(sizes.some(n=>n===0))throw Error('missing group');
  return sizes;
}
export function forward(rows,groups,count){
  validatePartition(groups,count);
  const width=rows[0].length;
  if(rows.some(row=>row.length!==width||row.some(x=>Number.isNaN(x)||x===Infinity)))throw Error('invalid log row');
  const out=Array.from({length:count},()=>Array(width).fill(-Infinity));
  for(let g=0;g<count;g++)for(let a=0;a<rows.length;a++)if(groups[a]===g)
    for(let k=0;k<width;k++)out[g][k]=logadd(out[g][k],rows[a][k]);
  return out;
}
function posterior(input,output,adjoint){return output===-Infinity?-Infinity:input-output+adjoint;}
export function oldPullback(rows,groups,outputs,channels){
  return channels.map(channel=>{
    const result=rows.map(row=>row.map(()=>-Infinity));
    for(let g=0;g<outputs.length;g++){
      const scatter=rows.map(row=>row.map(()=>-Infinity));
      for(let a=0;a<rows.length;a++)if(groups[a]===g)
        for(let k=0;k<rows[a].length;k++)scatter[a][k]=posterior(rows[a][k],outputs[g][k],channel[g][k]);
      for(let a=0;a<rows.length;a++)for(let k=0;k<rows[a].length;k++)result[a][k]=logadd(result[a][k],scatter[a][k]);
    }
    return result;
  });
}
export function partitionPullback(rows,groups,outputs,channels){
  return channels.map(channel=>rows.map((row,a)=>row.map((x,k)=>posterior(x,outputs[groups[a]][k],channel[groups[a]][k]))));
}
export function runChecks(){
  const records=[];let maxError=0,cells=0;
  const cases=[
    {name:'singletons',groups:[0,1,2],rows:[[0,-10],[-1000,-Infinity],[-5,-7]]},
    {name:'interleaved_unequal',groups:[1,0,2,1,0,1],rows:[[0,-1000],[-3,-Infinity],[-2,-Infinity],[-6,-1001],[-3.2,-Infinity],[-Infinity,-999]]},
    {name:'absent_support',groups:[0,1,0,1],rows:[[-Infinity,-1000],[-Infinity,-Infinity],[-Infinity,-1001],[-Infinity,-Infinity]]}
  ];
  for(const item of cases){
    const count=Math.max(...item.groups)+1,out=forward(item.rows,item.groups,count);
    const channels=[out.map((row,g)=>row.map((_,k)=>-.7*(g+1)-k)),out.map((row,g)=>row.map((_,k)=>(g+k)%2?-Infinity:-2.1-g))];
    const old=oldPullback(item.rows,item.groups,out,channels),next=partitionPullback(item.rows,item.groups,out,channels);
    for(let c=0;c<2;c++)for(let a=0;a<item.rows.length;a++)for(let k=0;k<item.rows[a].length;k++){
      const left=old[c][a][k],right=next[c][a][k];cells++;
      if(left===-Infinity||right===-Infinity){if(left!==right)throw Error('support changed');}
      else {const error=Math.abs(left-right);maxError=Math.max(maxError,error);if(error>1e-12)throw Error('partition pullback differs');}
    }
    // Independent analytic derivative exp(input)/sum(exp(input)), with shifting.
    for(let g=0;g<count;g++)for(let k=0;k<item.rows[0].length;k++){
      const indices=item.groups.flatMap((x,a)=>x===g?[a]:[]),m=Math.max(...indices.map(a=>item.rows[a][k]));
      if(m===-Infinity)continue;
      const z=indices.reduce((sum,a)=>sum+Math.exp(item.rows[a][k]-m),0);
      for(const a of indices){
        const probability=Math.exp(item.rows[a][k]-m)/z;
        const actual=Math.exp(next[0][a][k]-channels[0][g][k]);
        if(Math.abs(probability-actual)>2e-13)throw Error('independent derivative differs');
      }
    }
    records.push({name:item.name,aliases:item.rows.length,groups:count,channels:2,width:item.rows[0].length,passed:true});
  }
  let rejected=0;
  for(const [groups,count]of [[[0,2],3],[[0,-1],2],[[],1],[[.5],1]]){
    try{validatePartition(groups,count);}catch{rejected++;}
  }
  if(rejected!==4)throw Error('invalid partition admitted');
  return {experiment:'H040-exact-alias-flow-performance',kind:'pure_fp64_math_not_model_runtime',cases:records,cells,max_absolute_error:maxError,invalid_partitions_rejected:rejected,tolerance:1e-12,analytic_probability_tolerance:2e-13,reason:'FP64 epsilon times small reduction lengths; identical finite arithmetic and exact log-zero fan-in. Four independent intrinsic flows still require CUDA tests.'};
}
