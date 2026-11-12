import {test,expect} from 'bun:test';
import {chooseThreshold,micro,replayStep,frozenManifest} from './prepare-abstention-reports.mjs';
const document=()=>{
  const row=(slot,p,right=[],wrong=[],subject=[0,1])=>({document:'d',source:'redocred',language:'en',record_sha256:'hash',slot,step:4,
    subject,predicate_id:'redocred:P',object:[2,3],fact_probability:p,empty_probability:0.001,judged_right:right,judged_wrong:wrong});
  return {id:'d',source:'redocred',language:'en',record_sha256:'hash',diffusion:{steps:[{step:4,slots:8,emitted_slots:6,counts:[1,1,1]}],
    rows:[row(0,0,[[0,1,2]]),row(1,0.2,[[0,1,2]]),row(2,0.2,[],[[1,0,2]]),row(3,0.4,[],[[1,0,2]]),
      row(4,0.6,[],[],[4,5]),row(5,0.9,[],[],[4,5])]}};
};
test('sorted threshold sweep equals full replay with duplicate labelled and raw facts',()=>{
  const docs=[document()];const {curve}=chooseThreshold(docs,4);
  for(const point of curve){const {tau,...metrics}=point;expect(metrics).toEqual(micro(docs.map(d=>replayStep(d,4,tau))));}
  expect(curve.map(r=>r.tau)).toEqual([0,0.2,0.4,0.6,0.9]);
  expect(curve[1].tp).toBe(1);expect(curve[2].fp).toBe(1);expect(curve[4].unjudged_slots).toBe(1);
});
test('ties retain the smallest threshold and thresholds retain equal-probability outputs',()=>{
  const d=document();d.diffusion.rows=d.diffusion.rows.slice(0,2);d.diffusion.steps[0].emitted_slots=2;d.diffusion.steps[0].counts=[1,0,0];
  expect(chooseThreshold([d],4).tau).toBe(0);
  expect(replayStep(d,4,0.2).counts.tp).toBe(1);
});
test('invalid row coverage and changed native counts abort rather than publishing a result',()=>{
  const d=document();d.diffusion.steps[0].counts=[2,1,0];expect(()=>replayStep(d,4,0)).toThrow('native counts differ');
  const duplicate=document();duplicate.diffusion.rows[1].slot=0;expect(()=>replayStep(duplicate,4,0)).toThrow('invalid emitted row');
  const missing=document();missing.diffusion.rows.pop();expect(()=>replayStep(missing,4,0)).toThrow('incomplete emitted rows');
});

test('Rust-sorted object keys preserve manifest identity; changed bytes or content fail',()=>{
  const bytes=Buffer.from('{"source_file":"p","records":[{"partition":"report","id":"d"}]}');
  const hash=new Bun.CryptoHasher('sha256').update(bytes).digest('hex');
  const expected={manifest_sha256:hash,manifest:{records:[{id:'d',partition:'report'}],source_file:'p'}};
  expect(frozenManifest(expected,bytes)).toEqual(expected.manifest);
  expect(()=>frozenManifest(expected,Buffer.from(bytes+' '))).toThrow('frozen cohort differs');
  expect(()=>frozenManifest({...expected,manifest:{records:[],source_file:'p'}},bytes)).toThrow('frozen cohort differs');
});
