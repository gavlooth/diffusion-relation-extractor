#!/usr/bin/env bun
// Long training run in pieces that share the GPU with other jobs through runner.lock.
//
//   bun scripts/joint_run.ts run RUN_DIR                 pieces and validations until RUN_DIR/STOP exists
//   bun scripts/joint_run.ts piece RUN_DIR [--updates N] one piece (default: the run's piece length)
//   bun scripts/joint_run.ts validate RUN_DIR STEP [--indices 16,17]   validate the snapshot of STEP
//   bun scripts/joint_run.ts summary RUN_DIR STEP        rebuild STEP's summary from its slot outputs
//
// RUN_DIR/run.json holds the settings (see `Settings`). A piece takes the lock (flock -F, no
// polling), trains through scripts/prod_train.ts with --stop-at-step, saves, exits and so releases
// the lock; its last bundle is kept as RUN_DIR/snapshots/STEP (hard links: the trainer replaces a
// bundle by rename, never in place). Each snapshot is then validated in slots of at most
// `slot_seconds`, each slot one lock hold, so other jobs run between slots. A STOP file ends the
// current piece after its update (the trainer saves) or the current slot, and the driver exits;
// a restart validates what is missing and continues from the trainer's latest bundle.
//
// Validation: the reverse process on fixed native-54 documents (R = 1, `block_steps` calls per
// block) through the native54 GPU test of the pinned library test binary, from the source
// directory (burn.toml, cubecl.toml). Per document: exact −log P(labelled facts) at temperature 1
// at the first and the last call (per field kind on exhaustive documents), the first and last
// call's judged-only counts, drawn count against the labelled count, calls and seconds; the
// summary pairs last minus first with a document bootstrap interval (contract D9).
import { createHash } from 'node:crypto';
import { appendFileSync, closeSync, createReadStream, existsSync, mkdirSync, openSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { GPU_ENV } from '../experiments/tools/runner.mjs';

type Settings = {
  lock: string;                 // runner.lock
  source: string;               // source directory (burn.toml, cubecl.toml, scripts/prod_train.ts)
  binaries: string;             // sha256sum file pinning prod_train and library-tests
  prod_train: string; library_tests: string;
  options: string;              // prod_train options; output = the trainer's run directory
  first_step: number;           // step of the start bundle
  updates_per_piece: number;
  validation: {
    documents: number[];        // the fixed set (cohort indices)
    piece_documents: number[];  // validated after every piece
    full_every: number;         // the whole set after every n-th piece (piece 0 = the start)
    slot_seconds: number;       // one lock hold at most
    documents_per_slot: number; // before a document's seconds are measured
    block_steps: number; trajectories: number;
    bootstrap_samples: number; bootstrap_seed: number;
  };
};
const FAST_CORES = '5-9,15-19';
const NATIVE54_TEST = 'eval::modes::tests::native54_real_bundle_step_diagnostics_and_document_cost_gpu';
const SLOT_SETUP_SECONDS = 120; // bundle load and cohort tokenisation per slot, measured 70 s

const [command, runArgument, ...rest] = process.argv.slice(2);
if (!command || !runArgument) throw new Error('usage: joint_run.ts run|piece|validate|summary RUN_DIR ...');
const runDir = resolve(runArgument);
const settings: Settings = JSON.parse(readFileSync(join(runDir, 'run.json'), 'utf8'));
const options = JSON.parse(readFileSync(settings.options, 'utf8'));
const output: string = options.output;
const stopFile = join(runDir, 'STOP');
const log = (event: Record<string, unknown>) => {
  const line = JSON.stringify({ time: new Date().toISOString(), ...event });
  console.log(line); appendFileSync(join(runDir, 'driver.jsonl'), line + '\n');
};
const flag = (name: string) => { const at = rest.indexOf(name); return at < 0 ? undefined : rest[at + 1]; };

async function sha256(path: string) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest('hex');
}
async function checkBinaries() {
  const pinned = new Map(readFileSync(settings.binaries, 'utf8').split('\n').filter(line => /^[0-9a-f]{64} /.test(line))
    .map(line => [line.slice(66).trim(), line.slice(0, 64)]));
  for (const path of [settings.prod_train, settings.library_tests]) {
    const name = path.split('/').pop()!;
    if (pinned.get(name) !== await sha256(path)) throw new Error(`${path} does not match its pinned sha256 in ${settings.binaries}`);
  }
}
const latestStep = () => JSON.parse(readFileSync(join(output, 'latest', 'resume.json'), 'utf8')).next_step as number;
const snapshotDir = (step: number) => join(runDir, 'snapshots', String(step));
const validationDir = (step: number) => join(runDir, 'validation', String(step));

// One child under the lock; a STOP file sends SIGTERM once (the trainer saves after its update;
// a validation slot is read-only). Waiting for the lock is flock's blocking wait.
async function underLock(argv: string[], env: Record<string, string>, logPath: string) {
  const out = openSync(logPath, 'a');
  const child = Bun.spawn(['flock', '-F', settings.lock, ...argv], { cwd: settings.source, env: { ...process.env, ...env },
    stdout: out, stderr: out });
  let stopped = false;
  const stop = () => { if (!stopped) { stopped = true; child.kill('SIGTERM'); } };
  const watch = setInterval(() => { if (existsSync(stopFile)) stop(); }, 15_000);
  const signals = ['SIGINT', 'SIGTERM', 'SIGHUP'] as const;
  for (const signal of signals) process.on(signal, stop);
  const code = await child.exited;
  closeSync(out);
  clearInterval(watch);
  for (const signal of signals) process.off(signal, stop);
  return { code, stopped };
}

function keepSnapshot(step: number) {
  if (existsSync(snapshotDir(step))) return;
  mkdirSync(join(runDir, 'snapshots'), { recursive: true });
  const copy = Bun.spawnSync(['cp', '-al', join(output, 'latest'), snapshotDir(step)]);
  if (copy.exitCode !== 0) throw new Error(`cannot keep snapshot ${step}: ${copy.stderr}`);
}

async function piece(updates: number) {
  await checkBinaries();
  const start = latestStep();
  const target = start + updates;
  mkdirSync(join(runDir, 'pieces'), { recursive: true });
  const logPath = join(runDir, 'pieces', `${start}-${target}.log`);
  log({ kind: 'piece_queued', start, target });
  const began = Date.now();
  const { code, stopped } = await underLock(['bun', join(settings.source, 'scripts/prod_train.ts'), '--trainer', settings.prod_train,
    '--config', settings.options, '--stop-at-step', String(target)], {}, logPath);
  const reached = latestStep();
  log({ kind: 'piece_done', start, target, reached, code, stopped, seconds_including_lock_wait: (Date.now() - began) / 1000, log: logPath });
  if (code !== 0 && !stopped) throw new Error(`piece ${start}-${target} failed with exit ${code}; see ${logPath}`);
  if (reached > start) keepSnapshot(reached);
  return { reached, stopped };
}

const pieceIndex = (step: number) => (step - settings.first_step) / settings.updates_per_piece;
function documentsFor(step: number) {
  const index = pieceIndex(step);
  return Number.isInteger(index) && index % settings.validation.full_every === 0
    ? settings.validation.documents : settings.validation.piece_documents;
}

// The native54 test's NATIVE54_DOCUMENT_COST measurement, the fields read here.
type Nats = [number, number]; // [nats, the uniform guess's nats]
// log_probability is null when the event is impossible (serde writes −∞ as null).
type GoldCall = { call: number; log_probability: number | null; slot_scores: Nats | null;
  fields: { count: Nats; relation: Nats; subject: Nats; object: Nats; pair_coupling: number } | null };
type Counts = [number, number, number]; // judged-only [tp, fp, missed]
type Measurement = { index: number; id: string; record_sha256: string; calls: number; seconds_including_gold_diagnostics: number;
  steps: { step: number; counts: Counts; exhaustive_counts: Counts; drawn_facts: number }[];
  gold_likelihood: { labelled_facts: number; exhaustive: boolean; calls: GoldCall[] } };
function slotMeasurements(step: number): Measurement[] {
  const dir = validationDir(step);
  if (!existsSync(dir)) return [];
  return readdirSync(dir).filter(name => /^slot-\d+\.log$/.test(name)).flatMap(name => {
    const line = readFileSync(join(dir, name), 'utf8').split('\n').find(row => row.startsWith('NATIVE54_DOCUMENT_COST '));
    return line ? JSON.parse(line.slice('NATIVE54_DOCUMENT_COST '.length)).measurements as Measurement[] : [];
  });
}
// The last measured seconds of each document over every earlier validation; a slot that ran out
// of time counts as the slot's length.
function measuredSeconds() {
  const seconds = new Map<number, number>();
  const root = join(runDir, 'validation');
  if (!existsSync(root)) return seconds;
  for (const step of readdirSync(root).map(Number).sort((a, b) => a - b)) {
    const timedOut = join(validationDir(step), 'timed-out.json');
    if (existsSync(timedOut)) for (const index of JSON.parse(readFileSync(timedOut, 'utf8'))) seconds.set(index, settings.validation.slot_seconds);
    for (const m of slotMeasurements(step)) seconds.set(m.index, m.seconds_including_gold_diagnostics);
  }
  return seconds;
}
function slots(indices: number[]) {
  const measured = measuredSeconds();
  const { slot_seconds, documents_per_slot } = settings.validation;
  const unknown = (slot_seconds - SLOT_SETUP_SECONDS) / documents_per_slot;
  const groups: number[][] = [];
  let group: number[] = []; let used = SLOT_SETUP_SECONDS;
  for (const index of indices) {
    const cost = measured.get(index) ?? unknown;
    if (group.length > 0 && used + cost > slot_seconds) { groups.push(group); group = []; used = SLOT_SETUP_SECONDS; }
    group.push(index); used += cost;
  }
  if (group.length > 0) groups.push(group);
  return groups;
}

async function validate(step: number, indices: number[]) {
  await checkBinaries();
  const bundle = snapshotDir(step);
  if (!existsSync(bundle)) throw new Error(`no snapshot for step ${step}`);
  const dir = validationDir(step);
  mkdirSync(dir, { recursive: true });
  const done = new Set(slotMeasurements(step).map(m => m.index as number));
  const timedOutPath = join(dir, 'timed-out.json');
  const timedOut = new Set<number>(existsSync(timedOutPath) ? JSON.parse(readFileSync(timedOutPath, 'utf8')) : []);
  const pending = indices.filter(index => !done.has(index) && !timedOut.has(index));
  const { slot_seconds, block_steps, trajectories } = settings.validation;
  // A group that runs out of slot time is retried one document per slot; a single document that
  // runs out is recorded and left out of this step's summary.
  const queue = slots(pending);
  for (let group = queue.shift(); group; group = queue.shift()) {
    if (existsSync(stopFile)) return false;
    const slot = readdirSync(dir).filter(name => /^slot-\d+\.log$/.test(name)).length;
    const logPath = join(dir, `slot-${slot}.log`);
    log({ kind: 'validation_slot_queued', step, slot, documents: group });
    const began = Date.now();
    const { code, stopped } = await underLock(['timeout', '--kill-after=60', String(slot_seconds), 'taskset', '-c', FAST_CORES,
      settings.library_tests, '--ignored', '--exact', '--nocapture', NATIVE54_TEST], {
      ...GPU_ENV, RUST_MIN_STACK: '16777216', RUST_BACKTRACE: '1', DRE_TEST_GPU: '1', DRE_COMPONENT_PROFILE: '1',
      DRE_INTEGRATION_BUNDLE: bundle, DRE_INTEGRATION_OPTIONS: settings.options,
      DRE_NATIVE54_DOCUMENTS: group.join(','), DRE_NATIVE54_TRAJECTORIES: String(trajectories),
      DRE_NATIVE54_BLOCK_STEPS: String(block_steps) }, logPath);
    log({ kind: 'validation_slot_done', step, slot, documents: group, code, stopped, seconds_including_lock_wait: (Date.now() - began) / 1000 });
    if (stopped) return false;
    if ((code === 124 || code === 137) && group.length > 1) queue.unshift(...group.map(index => [index]));
    else if (code === 124 || code === 137) {
      timedOut.add(group[0]);
      writeFileSync(timedOutPath, JSON.stringify([...timedOut]));
    } else if (code !== 0) throw new Error(`validation slot ${slot} of step ${step} failed with exit ${code}; see ${logPath}`);
  }
  summary(step);
  return true;
}

// Deterministic document bootstrap (splitmix64 over the seed).
function bootstrap(n: number, statistic: (draw: number[]) => number | null) {
  const { bootstrap_samples, bootstrap_seed } = settings.validation;
  let state = BigInt(bootstrap_seed);
  const next = () => {
    state = (state + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
    let z = state; z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & 0xffffffffffffffffn;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & 0xffffffffffffffffn; z ^= z >> 31n;
    return Number(z % BigInt(n));
  };
  const values: number[] = [];
  for (let sample = 0; sample < bootstrap_samples; sample++) {
    const value = statistic(Array.from({ length: n }, next));
    if (value !== null && Number.isFinite(value)) values.push(value);
  }
  values.sort((a, b) => a - b);
  const at = (q: number) => values.length ? values[Math.min(values.length - 1, Math.floor(q * values.length))] : null;
  return { low: at(0.025), high: at(0.975), samples: values.length };
}

const ratio = (n: number, d: number) => d > 0 ? n / d : null;
const f1 = (precision: number | null, recall: number | null) =>
  precision === null || recall === null ? null : precision + recall > 0 ? 2 * precision * recall / (precision + recall) : 0;
function summary(step: number) {
  const measured = slotMeasurements(step).sort((a, b) => a.index - b.index);
  const documents = measured.map(m => {
    const calls = m.gold_likelihood.calls;
    const [first, last] = [calls[0], calls[calls.length - 1]];
    const steps = m.steps;
    const [firstStep, lastStep] = [steps[0], steps[steps.length - 1]];
    const facts = m.gold_likelihood.labelled_facts;
    const call = (c: GoldCall, s: Measurement['steps'][number]) => ({ call: c.call,
      nll: c.log_probability === null ? null : -c.log_probability,
      nll_per_fact: c.log_probability === null || !facts ? null : -c.log_probability / facts,
      fields: c.fields && { count: c.fields.count, relation: c.fields.relation, subject: c.fields.subject, object: c.fields.object,
        pair_coupling: c.fields.pair_coupling },
      own_slot_per_fact: c.slot_scores && facts ? c.slot_scores[0] / facts : null,
      best_slot_per_fact: c.slot_scores && facts ? c.slot_scores[1] / facts : null,
      counts: s.counts, exhaustive_counts: s.exhaustive_counts, drawn: s.drawn_facts });
    return { index: m.index, id: m.id, record_sha256: m.record_sha256, exhaustive: m.gold_likelihood.exhaustive,
      labelled_facts: facts, calls: m.calls, seconds: m.seconds_including_gold_diagnostics,
      first: call(first, firstStep), last: call(last, lastStep) };
  });
  const n = documents.length;
  const quality = (draw: number[], at: 'first' | 'last') => {
    let [tp, fp, missed, tpExhaustive, fpExhaustive] = [0, 0, 0, 0, 0];
    for (const i of draw) {
      const c = documents[i][at];
      tp += c.counts[0]; fp += c.counts[1]; missed += c.counts[2];
      tpExhaustive += c.exhaustive_counts[0]; fpExhaustive += c.exhaustive_counts[1];
    }
    const precision = ratio(tpExhaustive, tpExhaustive + fpExhaustive); const recall = ratio(tp, tp + missed);
    return { tp, fp, missed, precision_exhaustive: precision, recall, f1: f1(precision, recall) };
  };
  const all = documents.map((_, i) => i);
  const meanDifference = (value: (d: typeof documents[number], at: 'first' | 'last') => number | null) => (draw: number[]) => {
    const values = draw.map(i => { const [a, b] = [value(documents[i], 'first'), value(documents[i], 'last')];
      return a === null || b === null ? null : b - a; }).filter((v): v is number => v !== null && Number.isFinite(v));
    return values.length ? values.reduce((s, v) => s + v, 0) / values.length : null;
  };
  const paired = (statistic: (draw: number[]) => number | null) => ({ estimate: statistic(all), interval: bootstrap(n, statistic) });
  const qualityDifference = (key: 'f1' | 'recall' | 'precision_exhaustive' | 'tp') => (draw: number[]) => {
    const [a, b] = [quality(draw, 'first')[key], quality(draw, 'last')[key]];
    return a === null || b === null ? null : b - a;
  };
  const report = {
    step, documents_measured: n, piece: pieceIndex(step),
    timed_out: existsSync(join(validationDir(step), 'timed-out.json')) ? JSON.parse(readFileSync(join(validationDir(step), 'timed-out.json'), 'utf8')) : [],
    seconds: documents.reduce((s, d) => s + d.seconds, 0), calls: documents.reduce((s, d) => s + d.calls, 0),
    first: quality(all, 'first'), last: quality(all, 'last'),
    last_minus_first: {
      nll_per_fact: paired(meanDifference((d, at) => d[at].nll_per_fact)),
      own_slot_per_fact: paired(meanDifference((d, at) => d[at].own_slot_per_fact)),
      f1: paired(qualityDifference('f1')), recall: paired(qualityDifference('recall')),
      precision_exhaustive: paired(qualityDifference('precision_exhaustive')), tp: paired(qualityDifference('tp')),
      drawn_minus_labelled_absolute_exhaustive: paired(meanDifference((d, at) => d.exhaustive ? Math.abs(d[at].drawn - d.labelled_facts) : null)),
    },
    documents,
  };
  writeFileSync(join(validationDir(step), 'summary.json'), JSON.stringify(report, null, 1));
  const number = (v: number | null | undefined, digits = 2) => v === null || v === undefined ? '–' : v.toFixed(digits);
  const lines = [`step ${step}: ${n} documents, ${report.calls} calls, ${number(report.seconds, 0)} s` +
    (report.timed_out.length ? `, ran out of slot time: ${report.timed_out.join(',')}` : ''),
    'index  kind  facts  calls  s     | −logP/fact first  last | own-slot/fact first  last | best-slot/fact first last | drawn first last | tp first last',
    ...documents.map(d => [String(d.index).padStart(5), d.exhaustive ? 'exh ' : 'part', String(d.labelled_facts).padStart(5),
      String(d.calls).padStart(5), number(d.seconds, 0).padStart(5), '|', number(d.first.nll_per_fact), number(d.last.nll_per_fact), '|',
      number(d.first.own_slot_per_fact), number(d.last.own_slot_per_fact), '|', number(d.first.best_slot_per_fact), number(d.last.best_slot_per_fact),
      '|', d.first.drawn, d.last.drawn, '|', d.first.counts[0], d.last.counts[0]].join(' ')),
    ...documents.filter(d => d.exhaustive && d.first.fields).map(d => `  ${d.index} fields nats first→last (uniform): ` +
      (['count', 'relation', 'subject', 'object'] as const).map(k => `${k} ${number(d.first.fields[k][0])}→${number(d.last.fields?.[k]?.[0])} (${number(d.first.fields[k][1])})`).join(', ') +
      `, pair coupling ${number(d.first.fields.pair_coupling)}→${number(d.last.fields?.pair_coupling)}`),
    `first call: P(exh) ${number(report.first.precision_exhaustive, 3)} R ${number(report.first.recall, 3)} F1 ${number(report.first.f1, 3)} tp ${report.first.tp}`,
    `last call:  P(exh) ${number(report.last.precision_exhaustive, 3)} R ${number(report.last.recall, 3)} F1 ${number(report.last.f1, 3)} tp ${report.last.tp}`,
    ...Object.entries(report.last_minus_first).map(([k, v]) => `last − first ${k}: ${number(v.estimate, 3)} [${number(v.interval.low, 3)}, ${number(v.interval.high, 3)}]`)];
  writeFileSync(join(validationDir(step), 'summary.txt'), lines.join('\n') + '\n');
  log({ kind: 'validation_summary', step, path: join(validationDir(step), 'summary.txt') });
  console.log(lines.join('\n'));
}

function unvalidated() {
  const root = join(runDir, 'snapshots');
  if (!existsSync(root)) return [];
  return readdirSync(root).map(Number).filter(step => Number.isInteger(step))
    .filter(step => !existsSync(join(validationDir(step), 'summary.json'))).sort((a, b) => a - b);
}

if (command === 'piece') {
  await piece(Number(flag('--updates') ?? settings.updates_per_piece));
} else if (command === 'validate') {
  const step = Number(rest[0]);
  const indices = flag('--indices')?.split(',').map(Number) ?? documentsFor(step);
  await validate(step, indices);
} else if (command === 'summary') {
  summary(Number(rest[0]));
} else if (command === 'run') {
  if (!existsSync(join(output, 'latest'))) throw new Error(`${output}/latest is missing: place the start bundle there`);
  keepSnapshot(latestStep());
  while (!existsSync(stopFile)) {
    let complete = true;
    for (const step of unvalidated()) if (!(complete = await validate(step, documentsFor(step)))) break;
    if (!complete || existsSync(stopFile)) break;
    const { stopped } = await piece(settings.updates_per_piece);
    if (stopped) break;
  }
  log({ kind: 'stopped', step: latestStep(), stop_file: existsSync(stopFile) });
} else {
  throw new Error(`unknown command ${command}`);
}
