#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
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

async function verifyPhysicalTokenBudget(replay, targetManifest) {
  const adjustment = replay.packing_adjustment;
  if (!adjustment) return;
  const loadResume = path => readFile(join(path, 'resume.json'), 'utf8');
  const [originalManifest, originalResume, importedResume] = await Promise.all([
    readFile(join(adjustment.original, 'manifest.json'), 'utf8'), loadResume(adjustment.original), loadResume(replay.target)
  ]);
  const oldBudget = adjustment.original_budget;
  const budget = adjustment.physical_token_budget;
  const oldField = `"max_padded_tokens": ${oldBudget},`;
  const nextField = `"max_padded_tokens": ${budget},`;
  const originalHash = hash(originalResume);
  const importedHash = hash(importedResume);
  const original = JSON.parse(originalResume);
  requireThat(Number.isSafeInteger(budget) && budget > 0 && budget < oldBudget &&
    original.packing.max_padded_tokens === oldBudget && original.recorded_options.max_padded_tokens === oldBudget &&
    originalResume.split(oldField).length === 3 && importedResume === originalResume.replaceAll(oldField, nextField) &&
    originalManifest.split(originalHash).length === 2 &&
    targetManifest.toString('utf8') === originalManifest.replace(originalHash, importedHash) &&
    adjustment.imported === replay.target && adjustment.original_manifest_sha256 === hash(originalManifest) &&
    adjustment.imported_manifest_sha256 === replay.target_manifest_sha256 &&
    adjustment.original_resume_sha256 === originalHash && adjustment.imported_resume_sha256 === importedHash,
    'Physical packing import changed other saved state');
  for (const row of replay.rows) {
    requireThat(row.max_padded_tokens === budget && (await read(row.options)).max_padded_tokens === budget,
      'Physical packing import and replay options differ');
  }
}

async function admitDeployment() {
  const replay = await read(specification.replay_receipt);
  const [trainer, source, target] = await Promise.all([
    readFile(replay.trainer), readFile(join(replay.source, 'manifest.json')),
    readFile(join(replay.target, 'manifest.json'))
  ]);
  requireThat(replay.source_commit === specification.source_commit &&
    replay.trainer_sha256 === hash(trainer) && replay.source_manifest_sha256 === hash(source) &&
    replay.target_manifest_sha256 === hash(target), 'Deployment artifact identity differs');
  await verifyPhysicalTokenBudget(replay, target);
  if (specification.direct_resume) {
    const manifest = JSON.parse(target);
    const resume = await read(join(replay.target, 'resume.json'));
    requireThat(source.equals(target) && manifest.optimizer_steps === replay.source_step &&
      resume.next_step === replay.source_step && resume.packing.max_padded_tokens === specification.physical_token_budget &&
      resume.recorded_options.max_padded_tokens === specification.physical_token_budget,
    'Direct native resume changed the manifest, cursor or packing policy');
    for (const {file, sha256} of manifest.files) {
      const digest = createHash('sha256');
      for await (const bytes of createReadStream(join(replay.target, file))) digest.update(bytes);
      requireThat(digest.digest('hex') === sha256, `Native resume member changed: ${file}`);
    }
  } else if (specification.conversion_format === 'dre-v22-warm-start-1') {
    const conversion = await read(replay.conversion_receipt);
    requireThat(replay.source_manifest_sha256 === conversion.source_manifest_sha256, 'Conversion source differs');
    const bytes = await readFile(replay.verification_receipt);
    const verified = JSON.parse(bytes);
    requireThat(hash(bytes) === replay.verification_receipt_sha256 &&
      conversion.format === specification.conversion_format && conversion.optimizer_steps === replay.source_step &&
      verified.preserved_model_tensors === conversion.model_tensors.retained &&
      verified.fresh_model_tensors === conversion.model_tensors.initialized &&
      verified.preserved_h139_tensors === 6 && verified.zero_output_parameter_tensors === 18 &&
      verified.preserved_adam_tensors === conversion.adam_moments.retained &&
      verified.preserved_completed_circuit_tensors === 5 && verified.zero_pending_circuit_tensors === 7 &&
      verified.resume_bytes_identical, 'Wide Grassmann conversion was not verified');
  } else {
    const conversion = await read(replay.conversion_receipt);
    requireThat(replay.source_manifest_sha256 === conversion.source_manifest_sha256 &&
      conversion.optimizer_step === replay.source_step && conversion.old_tensors_identical === 701 &&
      conversion.grassmann_tensors_identical === 20 && conversion.new_tensors.length === 6 &&
      conversion.zero_output_weight_and_bias, 'Checkpoint extension was not verified');
  }
  requireThat(replay.rows.length === specification.hardest_batches.length, 'A hardest batch is missing');
  for (const [index, row] of replay.rows.entries()) {
    const expected = specification.hardest_batches[index];
    requireThat(hash(await readFile(row.batch)) === expected.batch_sha256 &&
      hash(await readFile(row.runtime_config)) === row.runtime_config_sha256 &&
      row.runtime_config_sha256 === replay.rows[0].runtime_config_sha256 &&
      (!specification.runtime_config_sha256 || row.runtime_config_sha256 === specification.runtime_config_sha256) &&
      (!specification.physical_token_budget || (await read(row.options)).max_padded_tokens === specification.physical_token_budget) &&
      row.batch_hash === expected.batch_hash && row.expected_documents === expected.documents &&
      row.executed_documents === expected.documents && row.step === replay.source_step + 1 &&
      row.seconds > 0 && row.peak_committed_bytes > 0 && row.peak_committed_bytes <= specification.gpu_limit_bytes &&
      Number.isFinite(row.loss) && Object.keys(row.gradient_groups ?? {}).length > 0 &&
      Object.values(row.gradient_groups).every(Number.isFinite) &&
      row.ooms === 0 && row.dropped_documents === 0 && row.new_recoveries === 0,
    `Incomplete admission for ${row.label}`);
  }
  return {verdict:'SURVIVES',scope:'native checkpoint and optimizer replay admission',...replay};
}

async function admit() {
  if (specification.replay_receipt) return admitDeployment();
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
    const encoderGeometry = measurement.encoder_grassmann ?? null;
    if (geometryRequired && specification.encoder_stages) {
      requireThat(encoderGeometry?.length && encoderGeometry.every(row =>
        Number.isFinite(row.source_rms) && Number.isFinite(row.source_max_abs) &&
        row.documents.length && row.documents.every(doc=>['ortho','chord','cos2'].every(key=>Number.isFinite(doc[key])))) &&
        specification.encoder_stages.every(stage=>encoderGeometry.some(row=>row.stage===stage)),
      `Missing encoder Grassmann stage measurements for ${measurement.index}`);
    }
    const scoring = (call, readout) => ({
      counts:readout.counts, entity_duplicates:readout.duplicate_entity_facts,
      nll:Object.fromEntries(['fixed','rematched','cost_matched'].map(key=>{
        const logp=call[`${key}_log_p_sum`];
        return [key,{sum:Number.isFinite(logp)?-logp:null,count:call[`${key}_assigned`]}];
      }))
    });
    const revisionSteps = measurement.refinement.steps;
    const remask = Object.fromEntries(['remasked','remasked_positive','kept_fields','returned_same','returned_changed']
      .map(key=>[key,sum(revisionSteps.map(call=>call[key]))]));
    requireThat(Object.values(remask).every(Number.isSafeInteger), `Missing revision counts for ${measurement.index}`);
    const first = scoring(measurement.gold_likelihood.calls[0], measurement.steps[0]);
    const last = scoring(measurement.gold_likelihood.calls.at(-1), measurement.steps.at(-1));
    documents.set(measurement.index, {record_sha256:measurement.record_sha256, draws, duplicateDraws,
      first,last,remask,trajectories:revisionSteps[0].trajectories,geometry,encoder_geometry:encoderGeometry,
      geometry_seconds:measurement.grassmann_diagnostic_seconds ?? null,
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
  const remasked = sum(entries.map(item=>item.remask.remasked)), kept = sum(entries.map(item=>item.remask.kept_fields));
  return {...scored,draws,duplicates,duplicate_share:ratio(duplicates,draws),remasked,kept,remask_share:ratio(remasked,remasked+kept)};
}

async function score() {
  const candidateSpec = {...specification.candidate};
  let warmSourceSpec;
  let warmSourceTrainingManifest;
  if (specification.replay_receipt) {
    const replay = await admitDeployment();
    candidateSpec.step = replay.source_step + specification.updates;
    const warmSummary = join(specification.control.run, 'validation', String(replay.source_step), 'summary.json');
    if (await Bun.file(warmSummary).exists() && (await read(warmSummary)).complete) {
      const evaluatedPath = join(specification.control.run, 'snapshots', String(replay.source_step), 'manifest.json');
      const evaluatedBytes = await readFile(evaluatedPath);
      const trainingOnly = new Set(['optimizer.bpk', 'optimizer_inventory.json', 'resume.json']);
      const inference = bundle => ({...bundle, files:bundle.files.filter(member=>!trainingOnly.has(member.file))
        .sort((left,right)=>left.file.localeCompare(right.file))});
      const paused = await read(join(replay.source, 'manifest.json'));
      requireThat(JSON.stringify(inference(JSON.parse(evaluatedBytes))) === JSON.stringify(inference(paused)),
        'The evaluated and paused warm-source bundles differ in inference state');
      warmSourceSpec = {...specification.control, step:replay.source_step, manifest_sha256:hash(evaluatedBytes)};
      warmSourceTrainingManifest = replay.source_manifest_sha256;
    }
  }
  const [control, candidate] = await Promise.all([loadArm(specification.control,false),loadArm(candidateSpec,true)]);
  const roster = specification.roster;
  requireThat(roster.every(index => control.documents.get(index).record_sha256 === candidate.documents.get(index).record_sha256),
    'The cohort record digests do not match');
  requireThat(roster.every(index => control.documents.get(index).trajectories === candidate.documents.get(index).trajectories),
    'The trajectory counts do not match');
  const refinementIncrease = (last, first) => {
    const end = last.nll.fixed.per_fact, start = first.nll.fixed.per_fact;
    return Number.isFinite(end) && Number.isFinite(start) ? end - start : null;
  };
  const metrics={recall:row=>row.recall, f1:row=>row.f1, duplicate_share:row=>row.duplicate_share,
    fixed_nll:row=>row.nll.fixed.per_fact, rematched_nll:row=>row.nll.rematched.per_fact,
    remask_share:row=>row.remask_share, refinement_fixed_slot_gold_nll_increase:refinementIncrease};
  const pairWith = baseline => {
    const delta = draw => {
      const left=measure(baseline,'last',draw), right=measure(candidate,'last',draw);
      const leftFirst=measure(baseline,'first',draw), rightFirst=measure(candidate,'first',draw);
      return Object.fromEntries(Object.entries(metrics).map(([field,get])=>{
        const a=get(left,leftFirst),b=get(right,rightFirst);
        return [field,Number.isFinite(a)&&Number.isFinite(b)?b-a:null];
      }));
    };
    const estimate=delta(roster);
    const generator=randomGenerator(specification.bootstrap_seed);
    const draws=Array.from({length:BOOTSTRAP_RESAMPLES},()=>delta(roster.map(()=>roster[Math.floor(generator()*roster.length)])));
    return Object.fromEntries(Object.keys(metrics).map(field=>{
      const values=draws.map(draw=>draw[field]).filter(Number.isFinite).sort((a,b)=>a-b);
      return [field,{estimate:estimate[field],ci95:values.length===draws.length?[percentile(values,0.025),percentile(values,0.975)]:null}];
    }));
  };
  const summarize=arm=>({step:arm.step,manifest:arm.manifest,seconds:arm.seconds,calls:arm.calls,
    first:measure(arm,'first',roster),last:measure(arm,'last',roster),within_refinement:arm.within_refinement,
    documents:roster.map(index=>({index,...arm.documents.get(index)}))});
  const historicalArm = specification.historical ? await loadArm(specification.historical,false) : null;
  const historical = historicalArm ?
    {...summarize(historicalArm),paired_terminal_delta:pairWith(historicalArm)} : null;
  if (historical) requireThat(historical.documents.every(row=>control.documents.get(row.index).record_sha256===row.record_sha256 &&
    control.documents.get(row.index).trajectories===row.trajectories), 'The historical cohort does not match');
  const warmSource = warmSourceSpec ? await loadArm(warmSourceSpec,false) : null;
  if (warmSource) requireThat(roster.every(index =>
    control.documents.get(index).record_sha256===warmSource.documents.get(index).record_sha256 &&
    control.documents.get(index).trajectories===warmSource.documents.get(index).trajectories),
  'The warm-source validation cohort does not match');
  let additionalControl = null;
  const extraStep = specification.additional_control_step;
  if (extraStep && extraStep !== warmSource?.step) {
    const extraSummary = join(specification.control.run, 'validation', String(extraStep), 'summary.json');
    if (await Bun.file(extraSummary).exists() && (await read(extraSummary)).complete) {
      const extra = await loadArm({run:specification.control.run,step:extraStep},false);
      requireThat(roster.every(index=>control.documents.get(index).record_sha256===extra.documents.get(index).record_sha256 &&
        control.documents.get(index).trajectories===extra.documents.get(index).trajectories),
      'The additional validation cohort does not match');
      additionalControl = {...summarize(extra),paired_terminal_delta:pairWith(extra)};
    }
  }
  return {verdict:'NOT_MEASURED',scope:'paired document comparison across training checkpoints',
    reason:'The optimizer updates also change shared weights. A same-checkpoint intervention and matched continuation are separate tests.',
    control:summarize(control),candidate:summarize(candidate),historical,additional_control:additionalControl,
    paired_terminal_delta:pairWith(control),
    warm_source:warmSource?{...summarize(warmSource),training_manifest:warmSourceTrainingManifest,
      paired_terminal_delta:pairWith(warmSource)}:null};
}

requireThat(testIndex === '0' || testIndex === '1', 'Expected test index 0 or 1');
const result = testIndex === '0' ? await admit() : await score();
console.log(JSON.stringify({id:entry.id,test_index:Number(testIndex),entry_commit:commit,entry_sha256:hash(await readFile(entryPath)),...result}));
