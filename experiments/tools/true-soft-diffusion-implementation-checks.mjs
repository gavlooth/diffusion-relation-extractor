#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve, dirname } from 'node:path';

const root = resolve(import.meta.dir, '../..');
const plan = JSON.parse(await readFile(resolve(root, 'experiments/results/H034-check-plan.json'), 'utf8'));
const args = process.argv.slice(2);
const tier = args[args.indexOf('--tier') + 1];
const selected = args.includes('--check') ? args[args.indexOf('--check') + 1] : undefined;
if (!['cpu', 'device', 'native'].includes(tier)) throw new Error('Use --tier cpu|device|native [--check NAME] [--from NAME]');
const first = args.includes('--from') ? args[args.indexOf('--from') + 1] : undefined;
const start = first === undefined ? 0 : plan[tier].findIndex(([, name]) => name === first);
if (start < 0) throw new Error('Unknown registered starting check');
const checks = plan[tier].slice(start).filter(([, name]) => selected === undefined || name === selected);
if (!checks.length) throw new Error('No registered check selected');
const target = process.env.CARGO_TARGET_DIR ?? '/home/heefoo/build-targets/diffusion-relation-extractor';
const logs = resolve(root, '.agents/H034-logs');
await mkdir(logs, { recursive: true });
const resultPath = resolve(root, 'experiments/results/H034-implementation-checks.json');
let results;
try { results = JSON.parse(await readFile(resultPath, 'utf8')); }
catch (error) { if (error.code !== 'ENOENT') throw error; results = { entry: plan.entry, attempts: [], overall: 'NOT_RUN' }; }
async function hash(path) {
  const digest = createHash('sha256');
  for await (const chunk of createReadStream(path)) digest.update(chunk);
  return digest.digest('hex');
}
const sources = ['Cargo.lock', 'crates/dre-relations/src/diffusion_process.rs', 'crates/dre-relations/src/field_state.rs',
  'crates/dre-relations/src/gpu_diffusion_noise.rs', 'crates/dre-relations/src/triplet_head.rs',
  'crates/dre-relations/src/triplet_completion.rs', 'crates/dre-relations/src/joint_circuit.rs',
  'crates/dre-relations/src/gpu_sampling.rs', 'crates/dre-relations/src/gpu_byte_evidence.rs',
  'crates/dre-relations/src/circuit_byte_condition.rs', 'crates/dre-relations/src/byte_contraction.rs',
  'src/train/production_triplet.rs', 'src/train/checkpoint_conversion.rs', 'src/train/checkpoint_conversion_tests.rs',
  'src/train/production_diffusion_smoke_tests.rs', 'src/extract.rs', 'src/config.rs'];
async function run(command, environment) {
  console.log(`$ ${command.join(' ')}`);
  const child = Bun.spawn(command, { cwd: root, env: { ...process.env, CARGO_TARGET_DIR: target, ...environment }, stdout: 'pipe', stderr: 'pipe' });
  const [stdout, stderr, code] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
  process.stdout.write(stdout); process.stderr.write(stderr);
  return { command, code, stdout, stderr };
}
const prepared = new Map();
for (const [pkg, name] of checks) {
  const started = performance.now();
  const record = { tier, package: pkg, name, status: 'FAIL', timestamp: new Date().toISOString(), sources: {} };
  for (const source of sources) record.sources[source] = await hash(resolve(root, source));
  record.planSha256 = await hash(resolve(root, 'experiments/results/H034-check-plan.json'));
  try {
    if (!prepared.has(pkg)) {
      const compile = await run(['cargo', 'test', '-p', pkg, '--lib', '--no-run', '--message-format=json'], {});
      record.compile = compile;
      if (compile.code) throw new Error(`Test executable compilation failed (${compile.code})`);
      const artifacts = compile.stdout.split('\n').flatMap(line => {
        try { const row = JSON.parse(line); return row.reason === 'compiler-artifact' && row.profile?.test && row.executable ? [row.executable] : []; }
        catch { return []; }
      });
      if (artifacts.length !== 1) throw new Error(`Expected one test executable, found ${artifacts.length}`);
      const executable = artifacts[0];
      const listing = await run([executable, '--list', '--format=terse'], {});
      if (listing.code) throw new Error('Test inventory listing failed');
      prepared.set(pkg, { executable, listing: listing.stdout, sha256: await hash(executable) });
    }
    const binary = prepared.get(pkg);
    const matches = binary.listing.split('\n').filter(line => line.endsWith(': test'))
      .map(line => line.slice(0, -6)).filter(full => full === name || full.endsWith(`::${name}`));
    if (matches.length !== 1) throw new Error(`Expected one registered test named ${name}, found ${matches.length}`);
    record.executable = binary.executable; record.executableSha256 = binary.sha256; record.fullName = matches[0];
    const environment = tier === 'cpu' ? {} : { DRE_TEST_GPU: '1' };
    if (tier === 'native') {
      if (!process.env.DRE_SMOKE_OUTPUT) throw new Error('Native smoke requires a new absolute DRE_SMOKE_OUTPUT path');
      environment.DRE_SMOKE_OUTPUT = resolve(process.env.DRE_SMOKE_OUTPUT);
      environment.DRE_FROZEN_V9_BUNDLE = resolve(root, plan.authentic_source.path);
      environment.DRE_FROZEN_V9_MANIFEST_SHA256 = plan.authentic_source.manifest_sha256;
    }
    record.environment = environment;
    const command = [binary.executable, matches[0], '--exact', '--nocapture'];
    if (tier !== 'cpu') command.push('--ignored');
    const executed = await run(command, environment);
    record.execution = executed;
    const summary = executed.stdout.match(/test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; (\d+) filtered out/);
    if (!summary || executed.code || summary[1] !== 'ok' || Number(summary[2]) !== 1 || Number(summary[3]) !== 0 || Number(summary[4]) !== 0)
      throw new Error('Required assertion did not execute exactly once and pass');
    record.counts = { passed: Number(summary[2]), failed: Number(summary[3]), ignored: Number(summary[4]) };
    record.status = 'PASS';
  } catch (error) { record.error = error.stack ?? String(error); }
  record.elapsedSeconds = (performance.now() - started) / 1000;
  results.attempts.push(record);
  results.overall = 'NOT_RUN';
  await writeFile(resultPath, JSON.stringify(results, null, 2) + '\n');
  await writeFile(resolve(logs, `${String(results.attempts.length).padStart(3, '0')}-${name}.json`), JSON.stringify(record, null, 2) + '\n');
  console.log(`${record.status}: ${name}`);
  if (record.status !== 'PASS') process.exit(1);
}
console.log('Selected correctness checks passed; overall admission still requires all registered checks and executable evidence.');
