// H119: the validation sweep of the decoding temperature on the slot-born head. docs/faithful_head_plan.md:328
// records the rule as S2 App. B.5: sweep {0.05, 0.1, 0.3, 0.5}, score by validation F1; 0.1 until swept.
// Fixed checkpoint, inference only. The 0.1 arm is the run's own saved validation of the same snapshot.
// usage, on dgx-christos:
//   bun sweep.mjs run RUN_DIR STEP OUT      one bundle copy per value, then one hold of both locks (HOLD_SECONDS)
//   bun sweep.mjs report RUN_DIR STEP OUT   OUT/result.json, OUT/table.txt
import { appendFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join, resolve } from 'node:path';

const ENTRY = 'H119-decoding-temperature-set-by-the-validation-sweep';
const CONTROL = '0.1';
const VALUES = ['0.05', '0.3', '0.5'];
// The owner's limit for one experiment (AGENTS.md, 2026-11-26): 20 minutes from the lock grant.
const HOLD_SECONDS = 20 * 60;
// scripts/joint_run.ts:87-89, the driver's validation process.
const FAST_CORES = '5-9,15-19';
const NATIVE54_TEST = 'eval::modes::tests::native54_real_bundle_step_diagnostics_and_document_cost_gpu';
const KILL_AFTER_SECONDS = 60;
const LOCKS = ['/home/christos/dre-scratch/experiments/runner.lock', '/tmp/dre-gpu.lock'];
const BUDGET = '/home/christos/dre-scratch/experiments/budget.jsonl';

const [command, runArgument, stepArgument, outArgument] = process.argv.slice(2);
if (!['run', 'hold', 'report'].includes(command) || !runArgument || !stepArgument || !outArgument) {
  throw new Error('usage: sweep.mjs run|report RUN_DIR STEP OUT');
}
const runDir = resolve(runArgument); const step = Number(stepArgument); const out = resolve(outArgument);
const settings = JSON.parse(readFileSync(join(runDir, 'run.json'), 'utf8'));
const snapshot = join(runDir, 'snapshots', String(step));
const validation = join(runDir, 'validation', String(step));
const sha256 = path => createHash('sha256').update(readFileSync(path)).digest('hex');
const sh = (argv, options = {}) => {
  const result = Bun.spawnSync(argv, { stdout: 'pipe', stderr: 'pipe', ...options });
  if (result.exitCode !== 0) throw new Error(`${argv.join(' ')}: ${result.stderr.toString()}`);
  return result.stdout.toString();
};

// The first NATIVE54_DOCUMENT_COST measurement of a log, with its readout and terminal-slot lines.
function readLog(path) {
  const lines = readFileSync(path, 'utf8').split('\n');
  const cost = lines.find(row => row.startsWith('NATIVE54_DOCUMENT_COST '));
  if (!cost) return undefined;
  const events = kind => lines.filter(row => row.startsWith('{') && row.includes(`"kind":"${kind}"`)).map(row => JSON.parse(row));
  return { measurement: JSON.parse(cost.slice('NATIVE54_DOCUMENT_COST '.length)).measurements[0],
    readouts: events('extract_readout'), terminal: events('terminal_slot') };
}
// The saved validation of the snapshot: each document's first measured slot log.
function controlLogs() {
  const byIndex = new Map();
  const names = readdirSync(validation).filter(name => /^slot-\d+\.log$/.test(name)).sort((a, b) => Number(a.slice(5, -4)) - Number(b.slice(5, -4)));
  for (const name of names) {
    const log = readLog(join(validation, name));
    if (log && !byIndex.has(log.measurement.index)) byIndex.set(log.measurement.index, log);
  }
  return byIndex;
}
const armDir = value => join(out, `temperature-${value}`);
const documentLog = (dir, index) => join(dir, `document-${index}.log`);

// A copy of the snapshot whose only change is guidance.decoding_temperature (config.json and its
// checksum in manifest.json). Every member is checked against the copy's manifest.
function derive(value) {
  const target = join(out, `bundle-${value}`);
  if (existsSync(target)) throw new Error(`${target} exists; use a fresh OUT`);
  sh(['cp', '-a', '--reflink=auto', snapshot, target]);
  const config = readFileSync(join(snapshot, 'config.json'), 'utf8');
  const field = `"decoding_temperature": ${CONTROL}`;
  if (config.split(field).length !== 2) throw new Error(`config.json does not hold ${field} exactly once`);
  const changed = config.replace(field, `"decoding_temperature": ${value}`);
  const bare = text => { const parsed = JSON.parse(text); delete parsed.guidance.decoding_temperature; return JSON.stringify(parsed); };
  if (bare(config) !== bare(changed) || JSON.parse(changed).guidance.decoding_temperature !== Number(value)) throw new Error('config.json differs beyond the temperature');
  writeFileSync(join(target, 'config.json'), changed);
  const [before, after] = [sha256(join(snapshot, 'config.json')), sha256(join(target, 'config.json'))];
  const manifest = readFileSync(join(snapshot, 'manifest.json'), 'utf8');
  if (manifest.split(before).length !== 2) throw new Error("manifest.json does not name config.json's checksum exactly once");
  writeFileSync(join(target, 'manifest.json'), manifest.replace(before, after));
  const members = JSON.parse(readFileSync(join(target, 'manifest.json'), 'utf8')).files;
  sh(['sha256sum', '-c', '--quiet', '-'], { cwd: target, stdin: Buffer.from(members.map(m => `${m.sha256}  ${m.file}\n`).join('')) });
  for (const name of readdirSync(snapshot)) {
    if (name === 'config.json' || name === 'manifest.json') continue;
    if (sha256(join(snapshot, name)) !== sha256(join(target, name))) throw new Error(`${name} differs from the snapshot`);
  }
  return { value, bundle: target, config_sha256: after, manifest_sha256: sha256(join(target, 'manifest.json')) };
}

if (command === 'run') {
  if (existsSync(out)) throw new Error(`${out} exists; use a fresh OUT`);
  if (!existsSync(join(validation, 'summary.json')) || !JSON.parse(readFileSync(join(validation, 'summary.json'), 'utf8')).complete) {
    throw new Error(`validation ${step} is not complete: the 0.1 arm is that saved validation`);
  }
  mkdirSync(out, { recursive: true });
  const binaries = readFileSync(settings.binaries, 'utf8');
  const provenance = { entry: ENTRY, tool_sha256: sha256(import.meta.path), run: runDir, step, binaries,
    library_tests_sha256: sha256(settings.library_tests), snapshot_manifest_sha256: sha256(join(snapshot, 'manifest.json')),
    bundles: VALUES.map(derive) };
  if (!binaries.includes(provenance.library_tests_sha256)) throw new Error('library-tests differs from binaries.sha256');
  writeFileSync(join(out, 'provenance.json'), JSON.stringify(provenance, null, 1));
  const hold = Bun.spawnSync(['flock', '-x', LOCKS[0], 'flock', '-x', LOCKS[1], process.execPath, import.meta.path, 'hold', runDir, String(step), out],
    { stdout: 'inherit', stderr: 'inherit' });
  for (const value of VALUES) rmSync(join(out, `bundle-${value}`), { recursive: true, force: true });
  process.exit(hold.exitCode);
}

if (command === 'hold') {
  const { GPU_ENV } = await import(join(settings.source, 'experiments/tools/runner.mjs'));
  const granted = Date.now(); const deadline = granted + HOLD_SECONDS * 1000;
  const { max_slots, max_calls, trajectories } = settings.validation;
  const base = { ...process.env, ...GPU_ENV, RUST_MIN_STACK: '16777216', RUST_BACKTRACE: '1', DRE_TEST_GPU: '1', DRE_COMPONENT_PROFILE: '1',
    DRE_INTEGRATION_OPTIONS: settings.options, DRE_NATIVE54_TRAJECTORIES: String(trajectories), DRE_MAX_SLOTS: String(max_slots), DRE_MAX_CALLS: String(max_calls) };
  const journal = [];
  // One document of one bundle, its own process and timer as in the driver; false when the hold's time is over.
  const one = (bundle, index, dir) => {
    const left = Math.floor((deadline - Date.now()) / 1000) - KILL_AFTER_SECONDS;
    if (left <= 0) return false;
    mkdirSync(dir, { recursive: true });
    const started = Date.now();
    const child = Bun.spawnSync(['sh', '-c', 'exec "$@" > "$0" 2>&1', documentLog(dir, index),
      'timeout', '--verbose', '-k', String(KILL_AFTER_SECONDS), String(left), 'taskset', '-c', FAST_CORES,
      settings.library_tests, '--ignored', '--exact', '--nocapture', NATIVE54_TEST],
      { env: { ...base, DRE_INTEGRATION_BUNDLE: bundle, DRE_NATIVE54_DOCUMENTS: String(index) } });
    journal.push({ bundle, index, code: child.exitCode, seconds: (Date.now() - started) / 1000 });
    return true;
  };
  // Cheapest documents first, by the saved 0.1 validation's seconds, so the time limit drops the slowest.
  const control = controlLogs();
  const order = settings.validation.documents.filter(index => control.has(index))
    .sort((a, b) => control.get(a).measurement.seconds_including_gold_diagnostics - control.get(b).measurement.seconds_including_gold_diagnostics);
  // The saved validation is reused as the 0.1 arm only if the snapshot reproduces it on one document.
  one(snapshot, order[0], join(out, 'reproduction'));
  // Document by document, every value before the next document: a time limit removes whole documents.
  let open = true;
  for (const index of order) {
    for (const value of VALUES) open = open && one(join(out, `bundle-${value}`), index, armDir(value));
    if (!open) break;
  }
  const ended = Date.now();
  writeFileSync(join(out, 'hold.json'), JSON.stringify({ locks: LOCKS, granted: new Date(granted).toISOString(), ended: new Date(ended).toISOString(),
    seconds: (ended - granted) / 1000, limit_seconds: HOLD_SECONDS, time_limit_reached: !open, order, journal }, null, 1));
  appendFileSync(BUDGET, JSON.stringify({ start: new Date(granted).toISOString(), end: new Date(ended).toISOString(),
    minutes: (ended - granted) / 60000, entries: [{ entry: ENTRY, test: 0 }], note: `H119 sweep at step ${step}, both locks held` }) + '\n');
  process.exit(0);
}

// scripts/joint_run.ts:480-496, the driver's document bootstrap (splitmix64 over the run's seed).
function bootstrap(n, statistic) {
  const { bootstrap_samples, bootstrap_seed } = settings.validation;
  let state = BigInt(bootstrap_seed);
  const next = () => {
    state = (state + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
    let z = state; z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & 0xffffffffffffffffn;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & 0xffffffffffffffffn; z ^= z >> 31n;
    return Number(z % BigInt(n));
  };
  const values = [];
  for (let sample = 0; sample < bootstrap_samples; sample++) {
    const value = statistic(Array.from({ length: n }, next));
    if (value !== null && Number.isFinite(value)) values.push(value);
  }
  values.sort((a, b) => a - b);
  const at = q => values.length ? values[Math.min(values.length - 1, Math.floor(q * values.length))] : null;
  return { low: at(0.025), high: at(0.975), samples: values.length };
}

if (command === 'report') {
  const control = controlLogs();
  const hold = JSON.parse(readFileSync(join(out, 'hold.json'), 'utf8'));
  const arms = Object.fromEntries(VALUES.map(value => [value, new Map(hold.order.flatMap(index => {
    const path = documentLog(armDir(value), index);
    const log = existsSync(path) ? readLog(path) : undefined;
    return log && log.measurement.index === index ? [[index, log]] : [];
  }))]));
  // V1: the snapshot reproduces the saved validation on the reproduction document.
  const reproduced = readLog(documentLog(join(out, 'reproduction'), hold.order[0]));
  const saved = control.get(hold.order[0]);
  const outcome = log => JSON.stringify([log.measurement.steps.map(s => [s.counts, s.drawn_facts, s.slots]), log.readouts]);
  const reproduction = { document: hold.order[0], measured: Boolean(reproduced), equal: Boolean(reproduced) && outcome(reproduced) === outcome(saved) };
  // V2: every terminal slot of an arm logs that arm's temperature (f32).
  const temperatures = Object.fromEntries(VALUES.map(value => [value, [...arms[value].values()]
    .every(log => log.terminal.every(slot => Math.abs(slot.temperature - Number(value)) < 1e-6))]));
  const controlTemperature = [...control.values()].every(log => log.terminal.every(slot => Math.abs(slot.temperature - Number(CONTROL)) < 1e-6));
  // Documents measured under every value and in the saved validation.
  const documents = hold.order.filter(index => VALUES.every(value => arms[value].has(index))).sort((a, b) => a - b);
  const logs = { [CONTROL]: control, ...arms };
  const call = (value, index, at) => { const steps = logs[value].get(index).measurement.steps; return at === 'first' ? steps[0] : steps[steps.length - 1]; };
  const ratio = (n, d) => d > 0 ? n / d : null;
  // Judged counts only: an output on an unlabelled pair is neither right nor wrong. Sums before ratios.
  const quality = (value, draw, at) => {
    let [tp, fp, missed] = [0, 0, 0];
    for (const i of draw) { const c = call(value, documents[i], at).counts; tp += c[0]; fp += c[1]; missed += c[2]; }
    const [precision, recall] = [ratio(tp, tp + fp), ratio(tp, tp + missed)];
    return { tp, fp, missed, judged_precision: precision, recall,
      judged_f1: precision === null || recall === null ? null : precision + recall > 0 ? 2 * precision * recall / (precision + recall) : 0 };
  };
  const all = documents.map((_, i) => i);
  const total = (value, field) => documents.reduce((sum, index) => sum + field(logs[value].get(index).measurement), 0);
  const last = m => m.steps[m.steps.length - 1];
  const arm = value => ({ first: quality(value, all, 'first'), last: quality(value, all, 'last'),
    drawn_facts_last: total(value, m => last(m).drawn_facts), emitted_slots_last: total(value, m => last(m).emitted_slots),
    distinct_raw_facts_last: total(value, m => last(m).distinct_raw_facts), slots_last: total(value, m => last(m).slots),
    calls: total(value, m => m.calls), seconds: total(value, m => m.seconds_including_gold_diagnostics) });
  const difference = (value, key) => {
    const statistic = draw => { const [a, b] = [quality(CONTROL, draw, 'last')[key], quality(value, draw, 'last')[key]]; return a === null || b === null ? null : b - a; };
    return { estimate: statistic(all), interval: documents.length >= 3 ? bootstrap(documents.length, statistic) : null };
  };
  const side = d => !d.interval || d.interval.low === null ? 'not measured' : d.interval.low > 0 ? 'higher' : d.interval.high < 0 ? 'lower' : 'not separated';
  const comparisons = Object.fromEntries(VALUES.map(value => {
    const differences = Object.fromEntries(['tp', 'fp', 'recall', 'judged_precision', 'judged_f1'].map(key => [key, difference(value, key)]));
    return [value, { minus_control_last_call: differences, judged_f1: side(differences.judged_f1), tp: side(differences.tp) }];
  }));
  const valid = reproduction.equal && controlTemperature && VALUES.every(value => temperatures[value]) && documents.length >= 3;
  const higher = VALUES.filter(value => comparisons[value].judged_f1 === 'higher');
  // The entry's readings: the claim's verdict on tp at 0.5, and the selection by the sweep's rule.
  const verdict = !valid ? 'NOT_MEASURED' : comparisons['0.5'].tp === 'lower' ? 'SURVIVES' : 'KILLED';
  const selection = !valid ? 'not measured'
    : higher.length ? `candidate ${higher.sort((a, b) => comparisons[b].minus_control_last_call.judged_f1.estimate - comparisons[a].minus_control_last_call.judged_f1.estimate)[0]}: repeat on tests[1]'s snapshots before any change`
    : '0.1 stays: no swept value has a higher last-call judged F1 beyond the document interval';
  const result = { entry: ENTRY, step, documents, labelled_facts: quality(CONTROL, all, 'last').tp + quality(CONTROL, all, 'last').missed,
    not_reached: hold.order.filter(index => !documents.includes(index)), hold: { seconds: hold.seconds, time_limit_reached: hold.time_limit_reached },
    validity: { reproduction, control_temperature: controlTemperature, arm_temperatures: temperatures, documents: documents.length },
    arms: Object.fromEntries([CONTROL, ...VALUES].map(value => [value, arm(value)])), comparisons, verdict, selection,
    per_document: documents.map(index => ({ index, ...Object.fromEntries([CONTROL, ...VALUES].map(value => [value,
      { first: call(value, index, 'first').counts, last: call(value, index, 'last').counts, calls: logs[value].get(index).measurement.calls,
        seconds: logs[value].get(index).measurement.seconds_including_gold_diagnostics }])) })) };
  writeFileSync(join(out, 'result.json'), JSON.stringify(result, null, 1));
  const number = (value, digits = 3) => value === null ? '–' : value.toFixed(digits);
  const row = value => { const a = result.arms[value]; const c = comparisons[value]?.minus_control_last_call;
    return [value.padEnd(5), `${a.first.tp}/${a.first.fp}/${a.first.missed}`.padEnd(10), `${a.last.tp}/${a.last.fp}/${a.last.missed}`.padEnd(10),
      number(a.first.judged_f1).padEnd(6), number(a.last.judged_f1).padEnd(6), number(a.last.recall).padEnd(6), number(a.last.judged_precision).padEnd(6),
      String(a.drawn_facts_last).padEnd(6), String(a.calls).padEnd(6), number(a.seconds, 0).padEnd(6),
      c ? `tp ${number(c.tp.estimate, 0)} [${number(c.tp.interval?.low ?? null, 0)}, ${number(c.tp.interval?.high ?? null, 0)}]  F1 ${number(c.judged_f1.estimate)} [${number(c.judged_f1.interval?.low ?? null)}, ${number(c.judged_f1.interval?.high ?? null)}]` : 'saved validation'].join(' ');
  };
  const table = [`H119 step ${step}: documents ${documents.join(',')} (${result.labelled_facts} labelled facts); not reached ${result.not_reached.join(',') || 'none'}; hold ${number(hold.seconds, 0)} s`,
    `validity: reproduction ${reproduction.equal}, temperatures ${controlTemperature && VALUES.every(value => temperatures[value])}`,
    'temp  first      last       F1first F1last recall prec   drawn  calls  s      last call minus 0.1 (95% document interval)',
    '      tp/fp/miss tp/fp/miss (judged only)', ...[CONTROL, ...VALUES].sort((a, b) => Number(a) - Number(b)).map(row),
    `verdict ${verdict}; selection: ${selection}`].join('\n');
  writeFileSync(join(out, 'table.txt'), table + '\n');
  console.log(table);
}
