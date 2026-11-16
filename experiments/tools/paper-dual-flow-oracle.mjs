// Independent raw joint-probability enumeration: no tested aggregation helpers.
export function enumerateConditional(model, target, condition) {
 const tuples=[];for(let r=0;r<2;r++)for(let a=0;a<3;a++)for(let b=0;b<3;b++)for(let c=0;c<3;c++)for(let d=0;d<3;d++)tuples.push([r,a,b,c,d]);
 const bank=[];for(let q=0;q<2;q++){bank[q]=[];for(let z=0;z<2;z++){const local=model.slots[q][z];bank[q][z]=[];for(const tuple of tuples){let mass=0;const edge=Array(6).fill(0),normal=Array(6).fill(0);
 for(let h0=0;h0<2;h0++)for(let h1=0;h1<2;h1++)for(let h2=0;h2<2;h2++)for(let h3=0;h3<2;h3++)for(let h4=0;h4<2;h4++){
 const h=[h0,h1,h2,h3,h4];let p=local.initial[h0];for(let f=0;f<5;f++)p*=local.leaves[f][h[f]][tuple[f]];for(let e=0;e<4;e++)p*=local.transition[h[e]][h[e+1]];mass+=p;edge[h0]+=p;normal[0]+=p*local.initial[0];normal[1]+=p*local.initial[1];
 for(let e=0;e<4;e++){const i=h[e],j=h[e+1];edge[2+2*i+j]+=p;normal[2+2*i]+=p*local.transition[i][0];normal[3+2*i]+=p*local.transition[i][1];}
 }bank[q][z].push({mass,edge,normal});}}
 }
 const den={mass:0,edge:Array(6).fill(0),normal:Array(6).fill(0)},num={mass:0,edge:Array(6).fill(0),normal:Array(6).fill(0)};
 for(let z=0;z<2;z++)for(let x=0;x<tuples.length;x++)for(let y=0;y<tuples.length;y++){
 const assignment=[tuples[x],tuples[y]];if(!condition(assignment))continue;const a=bank[0][z][x],b=bank[1][z][y],root=model.root[z],mass=root*a.mass*b.mass;
 const accepted=target(assignment);den.mass+=mass;if(accepted)num.mass+=mass;
 for(let k=0;k<6;k++){const edge=root*(a.edge[k]*b.mass+b.edge[k]*a.mass),normal=root*(a.normal[k]*b.mass+b.normal[k]*a.mass);den.edge[k]+=edge;den.normal[k]+=normal;if(accepted){num.edge[k]+=edge;num.normal[k]+=normal;}}
 }
 if(!(num.mass>0&&den.mass>0))throw Error('Oracle requires possible event and condition');
 const positive=[],negative=[];for(let k=0;k<6;k++){positive[k]=num.edge[k]/num.mass+den.normal[k]/den.mass;negative[k]=den.edge[k]/den.mass+num.normal[k]/num.mass;}
 return{positive,negative,logProbability:Math.log(num.mass/den.mass),numerator:{mass:num.mass,count:num.edge.map(x=>x/num.mass),normalizer:num.normal.map(x=>x/num.mass)},denominator:{mass:den.mass,count:den.edge.map(x=>x/den.mass),normalizer:den.normal.map(x=>x/den.mass)}};
}
export function rationalFourStateOracle(){
 const a=Array(4).fill(.25),w=Array.from({length:4},()=>Array(4).fill(.25)),p=w.map((row,i)=>row.map((_,j)=>(i<2)===(j<2)?3/8:1/8));
 const totals=[{mass:0,initial:Array(4).fill(0),edge:Array(16).fill(0),normal:Array(16).fill(0)},{mass:0,initial:Array(4).fill(0),edge:Array(16).fill(0),normal:Array(16).fill(0)}];
 for(let i=0;i<4**5;i++){let v=i;const h=[];for(let f=0;f<5;f++){h.push(v%4);v=Math.floor(v/4);}let mass=a[h[0]];for(let e=0;e<4;e++)mass*=p[h[e]][h[e+1]];
 for(const index of(h.every(k=>k<2)?[0,1]:[0])){const t=totals[index];t.mass+=mass;t.initial[h[0]]+=mass;for(let e=0;e<4;e++){const row=h[e];t.edge[4*row+h[e+1]]+=mass;for(let j=0;j<4;j++)t.normal[4*row+j]+=mass*p[row][j];}}
 }
 const [den,num]=totals,positive=[],negative=[];for(let k=0;k<16;k++){positive.push(num.edge[k]/num.mass+den.normal[k]/den.mass);negative.push(den.edge[k]/den.mass+num.normal[k]/num.mass);}
 const updated=w.map((row,i)=>{const raw=row.map((omega,j)=>omega*(omega+.05*positive[4*i+j])/(omega+.05*negative[4*i+j]));const sum=raw.reduce((x,y)=>x+y,0);return raw.map(x=>x/sum);});
 return{mass:num.mass,positive,negative,updated,initial_positive:num.initial.map((x,k)=>x/num.mass+a[k]),initial_negative:den.initial.map(x=>x/den.mass+.25)};
}
export function directUpdate(logWeights,positive,negative,alpha,reach){const out=[];for(const row of[[0,1],[2,3],[4,5]]){const values=row.map(i=>{const omega=Math.exp(logWeights[i]);return omega*(omega+alpha*positive[i]/reach[i])/(omega+alpha*negative[i]/reach[i]);});const sum=values.reduce((a,b)=>a+b,0);row.forEach((i,j)=>out[i]=values[j]/sum);}return out;}
