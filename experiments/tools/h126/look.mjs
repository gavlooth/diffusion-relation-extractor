// H126 offline look (before registration): per saved validation of slot-born-run-1 from step 9306, how many trajectories took an
// opening call inside n-hat + 1 < mu < 2(n-hat + 1), beside the slots, pooled candidates judged right and right facts at the
// last call. usage (on the training host): bun look.mjs
import fs from 'node:fs';
const root='/home/christos/dre-scratch/experiments/slot-born-run-1/validation';
const rows=[];
for(const step of fs.readdirSync(root).map(Number).filter(s=>s>=9306).sort((a,b)=>a-b)){
  for(const f of fs.readdirSync(`${root}/${step}`).filter(f=>/^slot-\d+\.log$/.test(f))){
    const line=fs.readFileSync(`${root}/${step}/${f}`,'utf8').split('\n').find(l=>l.startsWith('NATIVE54_DOCUMENT_COST '));
    if(!line)continue;
    for(const m of JSON.parse(line.slice(23)).measurements){
      const traj=new Map();
      for(const s of m.refinement.steps)for(const p of s.pressure??[]){
        const t=traj.get(p.trajectory)??{band:0,opens:0,minRatio:1,bandCstar:0,bandOpened:0,slots:0,opened:0,calls:0,firstBandLevel:null};
        t.calls++;t.slots=p.existing_slots+p.executed_openings;t.opened+=p.executed_openings;
        if(p.kind==='Open'&&!p.at_call_cap){t.opens++;const r=p.executed_next_level/p.level;t.minRatio=Math.min(t.minRatio,r);
          if(p.expected_missing>p.n_hat+1&&p.expected_missing<2*(p.n_hat+1)){t.band++;t.bandCstar+=p.tail_cut;t.bandOpened+=p.executed_openings;t.firstBandLevel??=p.executed_next_level;}}
        traj.set(p.trajectory,t);
      }
      const T=[...traj.values()],mean=k=>T.reduce((s,t)=>s+t[k],0)/T.length;
      const last=m.steps.at(-1);
      rows.push({step,index:m.index,gold:m.gold,tp:last.counts[0],fp:last.counts[1],pooled:last.pooled_facts,right:last.calibration.reduce((s,c)=>s+c.right,0),
        bandTraj:T.filter(t=>t.band>0).length,traj:T.length,minRatio:Math.min(...T.map(t=>t.minRatio)),slots:mean('slots'),calls:mean('calls'),
        bandCstar:mean('bandCstar'),bandOpened:mean('bandOpened')});
    }
  }
}
fs.writeFileSync(new URL('./rows.json',import.meta.url),JSON.stringify(rows));
const by=new Map();for(const r of rows){const k=r.index;(by.get(k)??by.set(k,[]).get(k)).push(r);}
const avg=(a,k)=>a.length?(a.reduce((s,r)=>s+r[k],0)/a.length).toFixed(2):'-';
console.log('doc gold | n(no band) tp slots right pooled | n(all four band) tp slots right pooled | n(mixed) tp slots');
for(const [k,a] of [...by].sort((x,y)=>x[0]-y[0])){const no=a.filter(r=>r.bandTraj===0),all=a.filter(r=>r.bandTraj===r.traj),mix=a.filter(r=>r.bandTraj>0&&r.bandTraj<r.traj);
  console.log(k,a[0].gold,'|',no.length,avg(no,'tp'),avg(no,'slots'),avg(no,'right'),avg(no,'pooled'),'|',all.length,avg(all,'tp'),avg(all,'slots'),avg(all,'right'),avg(all,'pooled'),'|',mix.length,avg(mix,'tp'),avg(mix,'slots'));}
const four=[4,16,17,18];const steps=[...new Set(rows.map(r=>r.step))];
console.log('step: band trajectories of 16 on docs 4,16,17,18; tp');
console.log(steps.map(s=>{const a=rows.filter(r=>r.step===s&&four.includes(r.index));return `${s}:${a.reduce((x,r)=>x+r.bandTraj,0)}/${a.reduce((x,r)=>x+r.tp,0)}`}).join(' '));
