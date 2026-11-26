#!/usr/bin/env bun
// Synthetic run outputs for report.mjs (no model output is read): DIR/pins.json, DIR/inputs (shards.json, roster.json,
// records, trusted inventory, two H105 chunk reports, stand-in binaries and bundle files) and DIR/out (every arm of
// run.sh) for 47 decision and 20 cohort documents. Each document: four trajectories stopping with two terminal slots
// (slot 0 hidden with P1(E) = 0.3 and control's decoding law 0.999; slot 1 revealed), three gold targets, a last
// readout pooling one legal emitted fact. Control's last call scores [1, 1, 5]. CASE (expected verdict, quality):
//   beats            candidate replays P(E) = 0.3; last call [2, 1, 4]                           SURVIVES, BEATS
//   unresolved       as beats, but even documents [2, 1, 4], odd ones [0, 1, 6]               SURVIVES, UNRESOLVED
//   down             as beats, but the candidate scores [0, 1, 6]                                SURVIVES, DOWN
//   guardrail_down   as beats, but the candidate's re-matched log P is -3 against -2   SURVIVES, GUARDRAIL_DOWN
//   killed           as beats, but the candidate replays P(E) = 0.999                              KILLED, BEATS
//   replay_mismatch  as beats, but control's replay is 2e-6 off the logged law on one slot   NOT_MEASURED, BEATS
//   missing_frame    as beats, but one document's frame omits trajectory 3                    NOT_MEASURED, BEATS
//   no_eligible      as beats, but every hidden slot has P1(E) = 0.6                          NOT_MEASURED, BEATS
//   unfinished       as beats, but the candidate's last decision shard is unrun (paused)  NOT_MEASURED, NOT_MEASURED
//   pin_mismatch     as beats, but one candidate shard names another binary          NOT_MEASURED, NOT_MEASURED
//   reproduction     as beats, but H105's first cohort document scores [9, 9, 9]               NOT_MEASURED, BEATS
//   deadline         as beats, but three control documents end at the deadline (counted; out of the presence
//                    reading)                                                                     SURVIVES, BEATS
//   no_readout       as beats, but one candidate document returns no readout ([0, 0, 7])        SURVIVES, BEATS
//   seed4_paused     as beats, but the seed-4 arm is paused after ten shards (sensitivity NOT_MEASURED; nothing
//                    else changes)                                                                SURVIVES, BEATS
// usage: bun experiments/tools/h107/synthetic.mjs CASE DIR
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { FLAGS, SIZES } from './report.mjs';

export const CASES = { beats: ['SURVIVES', 'BEATS'], unresolved: ['SURVIVES', 'UNRESOLVED'], down: ['SURVIVES', 'DOWN'],
  guardrail_down: ['SURVIVES', 'GUARDRAIL_DOWN'], killed: ['KILLED', 'BEATS'], replay_mismatch: ['NOT_MEASURED', 'BEATS'],
  missing_frame: ['NOT_MEASURED', 'BEATS'], no_eligible: ['NOT_MEASURED', 'BEATS'], unfinished: ['NOT_MEASURED', 'NOT_MEASURED'],
  pin_mismatch: ['NOT_MEASURED', 'NOT_MEASURED'], reproduction: ['NOT_MEASURED', 'BEATS'], deadline: ['SURVIVES', 'BEATS'],
  no_readout: ['SURVIVES', 'BEATS'], seed4_paused: ['SURVIVES', 'BEATS'] };
const sha = text => createHash('sha256').update(text).digest('hex');
const ENV = 'CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1';

export function build(kind, dir) {
  if (!(kind in CASES)) throw new Error(`unknown case ${kind}`);
  const inputs = join(dir, 'inputs'), out = join(dir, 'out');
  mkdirSync(inputs, { recursive: true });
  const write = (path, value) => { mkdirSync(join(path, '..'), { recursive: true }); const text = typeof value === 'string' ? value : JSON.stringify(value); writeFileSync(path, text); return sha(text); };
  const docs = [...Array(SIZES.decision + SIZES.cohort).keys()].map(i => {
    const set = i < SIZES.decision ? 'decision' : 'cohort', index = set === 'decision' ? i + 1 : i - SIZES.decision + 1;
    const record = { id: `doc-${i}`, source: 'redocred', language: 'en', text: 'a b', entities: [{ id: 0, mentions: [{ start: 0, end: 1 }] }, { id: 1, mentions: [{ start: 2, end: 3 }] }] };
    const line = JSON.stringify(record);
    return { i, set, index, id: record.id, line, line_sha256: sha(line), record_sha256: sha(`rust ${line}`) };
  });
  const recordsSha = write(join(inputs, 'validation.jsonl'), docs.map(d => d.line).join('\n') + '\n');
  const trustedSha = write(join(inputs, 'trusted.json'), { version: 1, records: docs.map(d => ({ record_sha256: d.record_sha256, facts: [[0, 1, 'P1']] })) });
  const shards = docs.map(d => ({ set: d.set, index: d.index, file: `shards/${d.set}-${d.index}.json`, sha256: sha(`shard ${d.i}`), id: d.id, record_sha256: d.record_sha256 }));
  const shardsSha = write(join(inputs, 'shards.json'), { shards });
  const rosterSha = write(join(inputs, 'roster.json'), { records: docs.filter(d => d.set === 'decision'), cohort20: docs.filter(d => d.set === 'cohort') });
  const deadlinesSha = write(join(inputs, 'deadlines.json'), Object.fromEntries(docs.map(d => [d.record_sha256, 600000])));
  const binaries = { control: { path: join(inputs, 'control'), sha256: write(join(inputs, 'control'), 'control'), source_commit: 'c'.repeat(40) },
    candidate: { path: join(inputs, 'candidate'), sha256: write(join(inputs, 'candidate'), 'candidate'), source_commit: 'd'.repeat(40) } };
  const bundles = { final_a: { dir: join(inputs, 'final-A'), model_sha256: 'e'.repeat(64), config_sha256: '1'.repeat(64) },
    seed4: { dir: join(inputs, 'final-A-seed4'), model_sha256: 'e'.repeat(64), config_sha256: '4'.repeat(64) } };
  const steps = (first, last, logp) => [{ step: 1, counts: first, slots: 8, labelled_log_p_sum: -5, rematched_log_p_sum: 3 * logp },
    { step: 6, counts: last, slots: 8, labelled_log_p_sum: -4, rematched_log_p_sum: 3 * logp }];
  const document = (d, { last, logp = -2, deadline = false, noReadout = false }) => ({ id: d.id, source: 'redocred', language: 'en', record_sha256: d.record_sha256,
    seconds: 20, diffusion: { termination: deadline ? 'deadline' : 'futility_stop', calls: 6, ...(noReadout ? { missed_without_readout: 7, steps: [] } : { steps: steps([0, 4, 6], last, logp) }) } });
  const gold = (d, logp) => ({ id: d.id, gold_likelihood: { calls: [{ call: 1, targets: [] }, { call: 6, targets: [0, 1, 2].map(k => ({ entity_triple: [0, 1, k], rematched: { log_p: logp, slot: k } })) }] } });
  const h105 = [];
  const pins = { entry: 'H107', binaries, bundles, shards: { dir: inputs, sha256: shardsSha, roster_sha256: rosterSha },
    deadlines: { path: join(inputs, 'deadlines.json'), sha256: deadlinesSha }, trusted_inventory: { path: join(inputs, 'trusted.json'), sha256: trustedSha },
    records: { path: join(inputs, 'validation.jsonl'), sha256: recordsSha }, h105: { reports: [] } };
  const p1 = kind === 'no_eligible' ? 0.6 : 0.3;
  const arms = [['control', 'decision'], ['candidate', 'decision'], ['control_seed4', 'decision'], ['control', 'cohort'], ['candidate', 'cohort'], ['replay_control', 'decision'], ['replay_candidate', 'decision']];
  for (const [arm, set] of arms) {
    const binary = arm.endsWith('candidate') ? binaries.candidate : binaries.control, bundle = arm === 'control_seed4' ? bundles.seed4 : bundles.final_a;
    for (const d of docs.filter(x => x.set === set)) {
      const D = join(out, `${arm}-${set}`, String(d.index).padStart(2, '0')), shard = shards.find(s => s.set === set && s.index === d.index);
      if (kind === 'unfinished' && arm === 'candidate' && set === 'decision' && d.index === SIZES.decision) { write(join(out, `${arm}-${set}`, 'paused.json'), { next_shard: d.index }); continue; }
      if (kind === 'seed4_paused' && arm === 'control_seed4' && d.index > 10) { write(join(out, `${arm}-${set}`, 'paused.json'), { next_shard: 11 }); continue; }
      const replay = arm.startsWith('replay_'), frames = arm === 'control' && set === 'decision';
      const environment = ENV + (frames ? ` DRE_TERMINAL_FRAMES=${D}/frames` : '');
      const args = replay ? `--replay-frames x` : `--bundle ${bundle.dir} --output ${D}/report.json ${FLAGS} --cohort ${shard.file} --trusted-inventory ${pins.trusted_inventory.path} --trusted-inventory-sha256 ${trustedSha} --deadlines ${pins.deadlines.path} --gold-likelihood on --modes proposed --threads 1`;
      const wrongPin = kind === 'pin_mismatch' && arm === 'candidate' && set === 'decision' && d.index === 5;
      write(join(D, 'provenance.json'), { arm, set, index: d.index, shard_sha256: shard.sha256, record_sha256: d.record_sha256, binary_sha256: wrongPin ? '0'.repeat(64) : binary.sha256,
        source_commit: binary.source_commit, model_sha256: replay ? '' : bundle.model_sha256, config_sha256: replay ? '' : bundle.config_sha256,
        deadlines_sha256: replay ? '' : deadlinesSha, inventory_sha256: replay ? '' : trustedSha, environment, args });
      write(join(D, 'run.json'), { exit: 0, seconds: 30, gpu_minutes: 0.5, timed_out: false });
      const slot = (t, s) => ({ kind: 'terminal_slot', row: t, trajectory: t, slot: s, p_no_relation: s === 0 ? 0.999 : 0.9, temperature: 0.1,
        unit: { p_no_relation: s === 0 ? p1 : 0.9 }, hidden: [s === 0, true, true, true, true], draw: { relation: 0 } });
      if (replay) {
        const candidate = arm === 'replay_candidate';
        const law = (t, s) => candidate ? (s === 0 && kind !== 'killed' ? 0.3 : 0.999 * (s === 0) + 0.9 * (s === 1))
          : (s === 0 ? 0.999 + (kind === 'replay_mismatch' && d.index === 2 && t === 0 ? 2e-6 : 0) : 0.9);
        const rows = [0, 1, 2, 3].flatMap(t => [0, 1].map(s => ({ kind: 'replay_slot', file: `frame-0000${t}.frame`, trajectory: t, slot: s,
          p_no_relation: law(t, s), unit_p_no_relation: s === 0 ? p1 : 0.9, relation_hidden: s === 0, temperature: 0.1 })));
        write(join(D, 'replay.jsonl'), rows.map(r => JSON.stringify(r)).join('\n') + '\n');
        continue;
      }
      const deadline = kind === 'deadline' && arm === 'control' && set === 'decision' && d.index <= 3;
      const noReadout = kind === 'no_readout' && arm === 'candidate' && set === 'decision' && d.index === 7;
      const candidate = arm === 'candidate';
      const last = !candidate ? [1, 1, 5] : kind === 'down' ? [0, 1, 6] : kind === 'unresolved' && d.index % 2 ? [0, 1, 6] : [2, 1, 4];
      const logp = candidate && kind === 'guardrail_down' ? -3 : -2;
      const log = [];
      for (const t of [0, 1, 2, 3]) for (const s of [0, 1]) log.push(slot(t, s));
      if (frames) for (const t of [0, 1, 2, 3]) if (!(kind === 'missing_frame' && d.index === 4 && t === 3))
        log.push({ kind: 'terminal_frame', file: `frame-0000${t}.frame`, bytes: 10, milliseconds: 100, rows: [{ chain_document: t, row: t, trajectory: t, slots: 2, terminal: true }] });
      log.push({ kind: 'extract_readout', call: 5, document: d.id, pooled: [[[0, 1], 'P1', [2, 3], 0.5, true, true]] });
      log.push({ kind: 'component_profile', name: 'extract_call_pass', seconds: candidate ? 3 : 1 });
      write(join(D, 'eval.err'), log.map(l => JSON.stringify(l)).join('\n') + '\n');
      const doc = document(d, { last, logp, deadline, noReadout });
      write(join(D, 'report.json'), { model_sha256: bundle.model_sha256, gold_likelihood: 'measured', memory: { cuda_allocator: { peak_committed_bytes: 1000 } },
        modes: { proposed_entities: { documents: [doc], failures: [], loss_stages: { documents: [gold(d, logp)] } } } });
      if (arm === 'control' && set === 'cohort') h105.push(kind === 'reproduction' && d.index === 1 ? { ...doc, diffusion: { ...doc.diffusion, steps: steps([9, 9, 9], last, logp) } } : doc);
    }
  }
  for (const [k, part] of [[1, h105.slice(0, 10)], [2, h105.slice(10)]]) {
    const path = join(inputs, `h105-chunk-${k}.json`);
    pins.h105.reports.push({ path, sha256: write(path, { modes: { proposed_entities: { documents: part } } }) });
  }
  write(join(dir, 'pins.json'), pins);
  return { pins: join(dir, 'pins.json'), out };
}

if (import.meta.main) {
  const [kind, dir] = Bun.argv.slice(2);
  if (!kind || !dir) throw new Error(`usage: synthetic.mjs ${Object.keys(CASES).join('|')} DIR`);
  console.log(JSON.stringify(build(kind, dir)));
}
