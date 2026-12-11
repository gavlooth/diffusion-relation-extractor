#!/usr/bin/env bun
// Compare exact traces of one frozen training batch across two checkouts.
import { createReadStream, mkdirSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

const help = `Usage: bun compare-updates.mjs --left BUILD --right BUILD --checkpoint FROZEN.pt
  --tokenizer FILE --roster BATCH.json --step N [--seed N | --draw-keys FILE] [--device cpu|cuda:0]
  [--python PATH] [--output DIRECTORY] [--max-calls N] [--all-own] [--time]
  [--deterministic warn|strict]

Both builds receive the same trusted checkpoint and roster. Seed + step + roster occurrence
reproduce the training keys; --draw-keys overrides them with a JSON array of 64-bit key strings.
Normal mode runs without stepping the optimizer; compares exact tensor bits (shape, dtype, SHA-256)
and literal policy values, in execution order inside each rollout; exit 1 denotes divergence.
--time runs one uninstrumented, synchronized trainer update per build in scratch memory.
--deterministic fixes the cuBLAS workspace and enables PyTorch deterministic algorithms in both workers.
Warn mode reports operations without deterministic implementations; strict mode rejects them.
The output directory keeps each full JSONL trace or timing report. No checkpoint is written.`;
const flags = ['left', 'right', 'checkpoint', 'tokenizer', 'roster', 'step', 'seed', 'draw-keys',
  'device', 'python', 'output', 'max-calls', 'deterministic'];
const { values: args } = parseArgs({ options: {
  ...Object.fromEntries(flags.map(name => [name, { type: 'string' }])),
  help: { type: 'boolean' }, 'all-own': { type: 'boolean' }, time: { type: 'boolean' },
} });
if (args.help) {
  console.log(help);
  process.exit(0);
}
for (const name of ['left', 'right', 'checkpoint', 'tokenizer', 'roster', 'step']) {
  if (!args[name]) throw Error(`Missing --${name}\n${help}`);
}
if (args.deterministic && !['warn', 'strict'].includes(args.deterministic)) {
  throw Error(`Expected --deterministic warn or strict\n${help}`);
}
const output = args.output ? resolve(args.output) : mkdtempSync(join(tmpdir(), 'dre-compare-'));
mkdirSync(output, { recursive: true });
const recorder = join(dirname(fileURLToPath(import.meta.url)), 'trace-update.py');

async function run(side) {
  const build = resolve(args[side]);
  const params = ['checkpoint', 'tokenizer', 'roster', 'draw-keys'].flatMap(
    name => args[name] ? [`--${name}`, resolve(args[name])] : []);
  for (const name of ['step', 'seed', 'max-calls', 'deterministic']) if (args[name]) params.push(`--${name}`, args[name]);
  for (const name of ['all-own', 'time']) if (args[name]) params.push(`--${name}`);
  const path = join(output, `${side}.jsonl`);
  const env = { ...process.env, PYTHONPATH: build, PYTHONDONTWRITEBYTECODE: '1' };
  if (args.deterministic) env.CUBLAS_WORKSPACE_CONFIG = ':4096:8';
  const proc = Bun.spawn([args.python || 'python', recorder, '--device', args.device || 'cpu', ...params], {
    cwd: build,
    env,
    stdout: Bun.file(path), stderr: 'inherit',
  });
  if (await proc.exited !== 0) throw Error(`${side} replay failed: ${path}`);
  return path;
}

async function load(path) {
  const events = new Map();
  const repeats = new Map();
  let done = false;
  for await (const line of createInterface({ input: createReadStream(path) })) {
    const { topic, phase, row, call, microbatch, quantity, key, ...payload } = JSON.parse(line);
    if (topic === 'completed') {
      done = true;
      continue;
    }
    const where = { topic, phase, row, call, microbatch, quantity, key };
    const location = JSON.stringify(where);
    const occurrence = repeats.get(location) || 0;
    repeats.set(location, occurrence + 1);
    events.set(`${location}:${occurrence}`, { where, occurrence, payload });
  }
  if (!done) throw Error(`Incomplete trace: ${path}`);
  return events;
}

function firstDifference(a, b, field = []) {
  if (Object.is(a, b)) return null;
  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object' ||
      Array.isArray(a) !== Array.isArray(b)) return { field, left: a, right: b };
  for (const key of new Set([...Object.keys(a), ...Object.keys(b)])) {
    const found = firstDifference(a[key], b[key], [...field, key]);
    if (found) return found;
  }
  return null;
}

const left = await run('left');
const right = await run('right');
if (args.time) {
  console.log(JSON.stringify({ left: await Bun.file(left).json(), right: await Bun.file(right).json(), output }));
} else {
  const [a, b] = await Promise.all([load(left), load(right)]);
  for (const location of new Set([...a.keys(), ...b.keys()])) {
    const l = a.get(location), r = b.get(location);
    const found = firstDifference(l?.payload, r?.payload);
    if (found) {
      const { where, occurrence } = l || r;
      console.log(JSON.stringify({ status: 'different', ...where, occurrence, ...found, output }, null, 2));
      process.exit(1);
    }
  }
  console.log(JSON.stringify({ status: 'identical', records: a.size, output }));
}
