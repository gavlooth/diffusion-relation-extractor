#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { readdir, readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { BOOTSTRAP_RESAMPLES, percentile, randomGenerator } from './decide.mjs';
import { validateEntryFile } from './validate-entry.mjs';

const [entryPath, testIndex] = process.argv.slice(2);
const {entry, commit} = await validateEntryFile(entryPath);
const specification = entry.native54;
const hash = text => createHash('sha256').update(text).digest('hex');
const read = async path => JSON.parse(await readFile(path, 'utf8'));
const sum = values => values.reduce((total, value) => total + value, 0);
const requireThat = (condition, message) => { if (!condition) throw new Error(message); };
const ratio = (numerator, denominator) => denominator ? numerator / denominator : 0;

async function admit() {
  const path = specification.replay_report;
  const bytes = await readFile(path);
  requireThat(hash(bytes) === specification.replay_report_sha256, 'The hardest-batch report changed');
  const replay = JSON.parse(bytes);
  requireThat(replay.trial_binary_sha256 === specification.trainer_sha256, 'Trainer identity differs');
  requireThat(replay.rows.length === specification.hardest_batches.length, 'A hardest batch is missing');
  for (const [index, row] of replay.rows.entries()) {
    const expected = specification.hardest_batches[index];
    requireThat(row.batch_hash === expected.batch_hash && row.complete && row.executed_documents === expected.documents
      && row.archived_v19.documents === expected.documents && row.recovery.length === 0
      && row.v20.peak_committed_bytes <= specification.gpu_limit_bytes, `Incomplete admission for ${row.label}`);
    requireThat(row.diagnostic.before.residual_max_abs === 0 && row.diagnostic.after.residual_max_abs > 0,
      `Unexpected residual on ${row.label}`);
  }
  return {verdict:'SURVIVES',scope:'optimizer replay cost and identity warm start',batches:replay.rows.map(row => ({
    workload:row.label,documents:row.executed_documents,control_seconds:row.archived_v19.seconds_per_update,
    treatment_seconds:row.v20.seconds_per_update,control_peak_bytes:row.archived_v19.peak_committed_bytes,
    treatment_peak_bytes:row.v20.peak_committed_bytes
  }))};
}

async function loadArm({run, step, manifest_sha256: expectedManifest}, geometryRequired) {
  const directory = join(run, 'validation', String(step));
  const summary = await read(join(directory, 'summary.json'));
  const manifest = hash(await readFile(join(run, 'snapshots', String(step), 'manifest.json')));
  requireThat(!expectedManifest || manifest === expectedManifest, 'Unexpected checkpoint manifest');
  requireThat(summary.step === step && summary.complete && summary.requested.length === specification.roster.length
    && summary.requested.every((index, at) => index === specification.roster[at]), 'Incomplete or different roster');
  const config = await read(join(run, 'snapshots', String(step), 'config.json'));
  const empty = config.ontology.labels.indexOf(config.ontology.no_relation);
  requireThat(empty >= 0, 'Missing EMPTY relation');
  const documents = new Map();
  for (const file of (await readdir(directory)).filter(name => /^slot-\d+\.log$/.test(name))) {
    const lines = (await readFile(join(directory, file), 'utf8')).split('\n');
    const prefix = 'NATIVE54_DOCUMENT_COST ';
    const summaryLine = lines.find(line => line.startsWith(prefix));
    if (!summaryLine) continue;
    const statement = JSON.parse(summaryLine.slice(prefix.length));
    const [measurement] = statement.measurements;
    requireThat(statement.manifest_sha256 === manifest && !documents.has(measurement.index), 'Mismatched or repeated validation measurement');
    const seen = new Set();
    let draws = 0, duplicateDraws = 0;
    for (const line of lines) {
      if (!line.startsWith('{') || !line.includes('"kind":"terminal_slot"')) continue;
      const item = JSON.parse(line);
      if (item.kind !== 'terminal_slot') continue;
      const {draw} = item;
      const span = endpoints => endpoints.every(Number.isInteger) && endpoints[0] < endpoints[1];
      if (draw.relation === empty || !span(draw.subject) || !span(draw.object)) continue;
      ++draws;
      const key = JSON.stringify([item.row,item.trajectory,draw.relation,draw.subject,draw.object]);
      if (seen.has(key)) ++duplicateDraws;
      seen.add(key);
    }
    const geometry = measurement.grassmann_terminal ?? null;
    requireThat(!geometryRequired || geometry && ['ortho','chord','cos2','residual_rms','residual_max_abs'].every(key => Number.isFinite(geometry[key])),
      `Missing geometric measurements for ${measurement.index}`);
    const scoring = (call, readout) => ({
      counts:readout.counts, entity_duplicates:readout.duplicate_entity_facts,
      nll:Object.fromEntries(['fixed','rematched','cost_matched'].map(key=>{
        const logp=call[`${key}_log_p_sum`];
        return [key,{sum:Number.isFinite(logp)?-logp:null,count:call[`${key}_assigned`]}];
      }))
    });
    const first = scoring(measurement.gold_likelihood.calls[0], measurement.steps[0]);
    const last = scoring(measurement.gold_likelihood.calls.at(-1), measurement.steps.at(-1));
    documents.set(measurement.index, {record_sha256:measurement.record_sha256, draws, duplicateDraws,
      first,last,geometry,geometry_seconds:measurement.grassmann_diagnostic_seconds ?? null,
      cuda_peak_bytes:measurement.memory_before_grassmann_diagnostics?.cuda_allocator?.peak_committed_bytes ?? null});
  }
  requireThat(documents.size === specification.roster.length && specification.roster.every(index => documents.has(index)), 'Validation logs do not cover the roster');
  return { step, manifest, seconds:summary.seconds, calls:summary.calls, within_refinement:summary.last_minus_first, documents };
}

function measure(arm, side, draw) {
  const entries = draw.map(index => arm.documents.get(index));
  const rows = entries.map(row => row[side]);
  const [tp, fp, missed] = [0,1,2].map(field => sum(rows.map(row => row.counts[field])));
  const nll = Object.fromEntries(['fixed','rematched','cost_matched'].map(key=>{
    const present = rows.map(row=>row.nll[key]).filter(item=>item.count>0);
    const count=sum(present.map(item=>item.count));
    return [key,{per_fact:count&&present.every(item=>item.sum!==null)?sum(present.map(item=>item.sum))/count:null,count}];
  }));
  const scored = {tp,fp,missed,recall:ratio(tp,tp+missed),f1:ratio(2*tp,2*tp+fp+missed),nll,
    entity_duplicates:sum(rows.map(row=>row.entity_duplicates??0))};
  if (side === 'first') return scored;
  const draws = sum(entries.map(item=>item.draws)), duplicates = sum(entries.map(item=>item.duplicateDraws));
  return {...scored,draws,duplicates,duplicate_share:ratio(duplicates,draws)};
}

async function score() {
  const [control, candidate] = await Promise.all([loadArm(specification.control,false),loadArm(specification.candidate,true)]);
  const roster = specification.roster;
  requireThat(roster.every(index => control.documents.get(index).record_sha256 === candidate.documents.get(index).record_sha256),
    'The cohort record digests do not match');
  const metrics={recall:row=>row.recall, f1:row=>row.f1, duplicate_share:row=>row.duplicate_share,
    fixed_nll:row=>row.nll.fixed.per_fact};
  const delta = draw => {
    const left=measure(control,'last',draw), right=measure(candidate,'last',draw);
    return Object.fromEntries(Object.entries(metrics).map(([field,get])=>{
      const a=get(left),b=get(right);
      return [field,Number.isFinite(a)&&Number.isFinite(b)?b-a:null];
    }));
  };
  const estimate=delta(roster);
  const generator=randomGenerator(specification.bootstrap_seed);
  const draws=Array.from({length:BOOTSTRAP_RESAMPLES},()=>delta(roster.map(()=>roster[Math.floor(generator()*roster.length)])));
  const paired=Object.fromEntries(Object.keys(metrics).map(field=>{
    const values=draws.map(draw=>draw[field]).filter(Number.isFinite).sort((a,b)=>a-b);
    return [field,{estimate:estimate[field],ci95:values.length===draws.length?[percentile(values,0.025),percentile(values,0.975)]:null}];
  }));
  const summarize=arm=>({step:arm.step,manifest:arm.manifest,seconds:arm.seconds,calls:arm.calls,
    first:measure(arm,'first',roster),last:measure(arm,'last',roster),within_refinement:arm.within_refinement,
    documents:roster.map(index=>({index,...arm.documents.get(index)}))});
  return {verdict:'NOT_MEASURED',scope:'paired document comparison across training checkpoints',
    reason:'The 26 updates also change shared weights. A same-checkpoint layer ablation and matched continuation are separate tests.',
    control:summarize(control),candidate:summarize(candidate),paired_terminal_delta:paired};
}

requireThat(testIndex === '0' || testIndex === '1', 'Expected test index 0 or 1');
const result = testIndex === '0' ? await admit() : await score();
console.log(JSON.stringify({id:entry.id,test_index:Number(testIndex),entry_commit:commit,entry_sha256:hash(await readFile(entryPath)),...result}));
