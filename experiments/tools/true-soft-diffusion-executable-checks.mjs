#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { lstat, readFile, realpath, writeFile } from 'node:fs/promises';
import { isAbsolute, relative, resolve } from 'node:path';
import { verifyCudaBuildReceipt } from './cuda-build-receipt.mjs';

const root = resolve(import.meta.dir, '../..');
const args = process.argv.slice(2);
const entry = args.includes('--entry') ? args[args.indexOf('--entry') + 1] : 'H034';
if (!['H034','H037'].includes(entry)) throw new Error('Unknown executable-check entry');
const backend = args.includes('--backend') ? args[args.indexOf('--backend') + 1] : 'vulkan';
if (!['cuda', 'vulkan'].includes(backend)) throw new Error('Use --backend cuda|vulkan');
if (entry === 'H037' && backend !== 'cuda') throw new Error('H037 requires actual Spark CUDA');
const requestedArtifacts = args.includes('--artifacts') ? args[args.indexOf('--artifacts') + 1] : resolve(root, 'experiments/results');
if (!requestedArtifacts || !isAbsolute(requestedArtifacts)) throw new Error('--artifacts must be an absolute existing directory');
const artifacts = await realpath(requestedArtifacts);
const requestedFixture = args.includes('--fixture') ? args[args.indexOf('--fixture') + 1] :
  args.find((arg, index) => !arg.startsWith('--') && (index === 0 || !['--backend', '--artifacts', '--entry', '--build-receipt', '--compiler-artifacts'].includes(args[index - 1])));
if (!requestedFixture || !isAbsolute(requestedFixture)) throw new Error('--fixture must be an absolute native smoke directory');
const fixture = await realpath(requestedFixture);
function inside(directory, path) {
  const rel = relative(directory, path);
  return rel !== '' && rel !== '..' && !rel.startsWith('../') && !isAbsolute(rel);
}
if (!inside(artifacts, fixture)) throw new Error('Native smoke fixture must stay inside --artifacts');
const report = JSON.parse(await readFile(resolve(fixture, 'report.json'), 'utf8'));
if (report.kind !== 'native_gpu_diffusion_smoke' || report.optimizer_updates !== 2 || report.reverse_calls !== 12)
  throw new Error('A completed real native GPU smoke is required');
const options = JSON.parse(await readFile(resolve(fixture, 'options.json'), 'utf8'));
const plan = JSON.parse(await readFile(resolve(root, `experiments/results/${entry}-check-plan.json`), 'utf8'));
const binaries = resolve(process.env.CARGO_TARGET_DIR ?? resolve(artifacts, 'target'), backend === 'cuda' ? 'release' : 'debug');
const resultPath = resolve(artifacts, `${entry}-executable-checks.json`);
let verifiedBuild;
if (entry === 'H037') {
  const receipt = args.includes('--build-receipt') ? args[args.indexOf('--build-receipt') + 1] : undefined;
  const inventory = args.includes('--compiler-artifacts') ? args[args.indexOf('--compiler-artifacts') + 1] : undefined;
  if (!receipt || !inventory) throw new Error('H037 public CLI checks require the successful build receipt and compiler inventory');
  verifiedBuild = await verifyCudaBuildReceipt(receipt, root, inventory);
  const prior = JSON.parse(await readFile(resolve(artifacts, 'H037-implementation-checks.json'), 'utf8'));
  for (const tier of ['cpu','device','native','authentic']) for (const [pkg,name] of plan[tier]) {
    const attempt = prior.attempts.findLast(row => row.tier === tier && row.package === pkg && row.name === name);
    if (attempt?.status !== 'PASS' || attempt.counts?.passed !== 1 || attempt.counts.failed !== 0 || attempt.counts.ignored !== 0
        || attempt.buildReceiptSha256 !== verifiedBuild.sha256 || attempt.planSha256 !== await hash(resolve(root, 'experiments/results/H037-check-plan.json')))
      throw new Error(`H037 public execution lacks a compatible prerequisite: ${name}`);
  }
}
try {
  await lstat(resultPath);
  if (!inside(artifacts, await realpath(resultPath))) throw new Error('Result path escapes --artifacts');
} catch (error) {
  if (error.code !== 'ENOENT') throw error;
  try { await lstat(resultPath); throw new Error('Result path is a dangling symlink'); }
  catch (missing) { if (missing.code !== 'ENOENT') throw missing; }
}
const results = { entry: plan.entry, kind: entry === 'H037' ? 'actual_public_executable_correctness' : 'actual_local_executable_correctness',
  backend, fixture, attempts: [], overall: 'NOT_RUN', ...(verifiedBuild ? { buildReceiptSha256: verifiedBuild.sha256, buildCommit: verifiedBuild.receipt.source.commit } : {}) };
async function outputPath(path) {
  const target = resolve(path);
  if (!inside(artifacts, target)) throw new Error(`Output must stay inside --artifacts: ${path}`);
  const parent = await realpath(resolve(target, '..'));
  if (parent !== artifacts && !inside(artifacts, parent)) throw new Error(`Output parent escapes --artifacts: ${path}`);
  try {
    await lstat(target);
    if (!inside(artifacts, await realpath(target))) throw new Error(`Output escapes --artifacts: ${path}`);
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
    try { await lstat(target); throw new Error(`Dangling output path: ${path}`); }
    catch (missing) { if (missing.code !== 'ENOENT') throw missing; }
  }
}
function cliValue(command, flag) {
  const index = command.indexOf(flag);
  if (index < 0 || index + 1 >= command.length) throw new Error(`Missing fixture CLI ${flag}`);
  return resolve(command[index + 1]);
}
async function validateFixtureOutputs() {
  const bundle = resolve(fixture, 'cli-gaussian/latest');
  const trainingOptions = resolve(fixture, 'train-options.json');
  if (cliValue(options.migration_cli, '--output') !== bundle ||
      cliValue(options.train_cli, '--config') !== trainingOptions ||
      cliValue(options.extract_cli, '--bundle') !== bundle ||
      cliValue(options.extract_cli, '--report') !== resolve(fixture, 'cli-extract-report.json'))
    throw new Error('Fixture CLI paths do not match the retained smoke directory');
  const trainOptions = JSON.parse(await readFile(trainingOptions, 'utf8'));
  if (resolve(trainOptions.output) !== resolve(fixture, 'cli-gaussian'))
    throw new Error('Fixture training output does not match the retained smoke directory');
  for (const path of [bundle, trainOptions.output, resolve(fixture, 'authentic-cli-converted'),
    resolve(fixture, 'cli-extract-report.json'), resolve(fixture, 'authentic-cli-extract-report.json')])
    await outputPath(path);
}
async function hash(path) {
  const digest = createHash('sha256');
  for await (const chunk of createReadStream(path)) digest.update(chunk);
  return digest.digest('hex');
}
async function run(name, args, suffix = name) {
  const binary = resolve(binaries, name);
  const record = { name, suffix, backend, binary, binarySha256: await hash(binary), command: [binary, ...args], status: 'FAIL' };
  if (verifiedBuild && (verifiedBuild.receipt.binaries[name]?.path !== binary || verifiedBuild.receipt.binaries[name].sha256 !== record.binarySha256))
    throw new Error(`Public executable is not the receipt-bound build: ${name}`);
  const started = performance.now();
  results.attempts.push(record);
  try {
    console.log(`$ ${record.command.join(' ')}`);
    const child = Bun.spawn(record.command, { cwd: root, env: process.env, stdout: 'pipe', stderr: 'pipe' });
    const timer = setTimeout(() => child.kill('SIGKILL'), 900_000);
    const collect = async (stream, output) => {
      let text = ''; const decoder = new TextDecoder();
      for await (const bytes of stream) { const part = decoder.decode(bytes, { stream: true }); text += part; output.write(part); }
      const tail = decoder.decode(); text += tail; output.write(tail); return text;
    };
    const [stdout, stderr, code] = await Promise.all([collect(child.stdout, process.stdout), collect(child.stderr, process.stderr), child.exited]);
    clearTimeout(timer);
    Object.assign(record, { stdout, stderr, code });
    if (code !== 0) throw new Error(`${suffix} failed (${code})`);
    record.status = 'PASS';
    return record;
  } finally {
    record.elapsedSeconds = (performance.now() - started) / 1000;
    await writeFile(resultPath, JSON.stringify(results, null, 2) + '\n');
  }
}
function assertCalls(report) {
  for (const rows of [report.step_checks, report.call_readouts]) {
    if (rows?.length !== 12 || rows.some((row, index) => row.step !== index + 1)) throw new Error('Actual calls must be exactly1..12');
  }
  if (!report.step_checks.every(row => row.source_unchanged && row.input_ids_unchanged)) throw new Error('Source/token identity changed');
}
try {
await validateFixtureOutputs();
results.optionsSha256 = await hash(resolve(fixture, 'options.json'));
results.trainingOptionsSha256 = await hash(resolve(fixture, 'train-options.json'));
results.documentSha256 = await hash(resolve(fixture, 'document.txt'));
results.nativeReportSha256 = await hash(resolve(fixture, 'report.json'));
const configuredFrozen = process.env.DRE_FROZEN_V9_BUNDLE ??
  (backend === 'cuda' ? plan.authentic_source.remote_immutable_path : plan.authentic_source.path);
if (!configuredFrozen) throw new Error(`No ${backend} frozen source configured in plan or DRE_FROZEN_V9_BUNDLE`);
const frozen = resolve(root, configuredFrozen);
if (await hash(resolve(frozen, 'manifest.json')) !== plan.authentic_source.manifest_sha256) throw new Error('Frozen original manifest identity mismatch');
const authenticOutput = resolve(fixture, 'authentic-cli-converted');
await run('migrate_soft_diffusion', ['--source', frozen, '--output', authenticOutput, '--source-commit', options.source_commit], 'authentic_conversion');
await run('migrate_soft_diffusion', options.migration_cli, 'synthetic_conversion');
const bundle = resolve(fixture, 'cli-gaussian/latest');
const before = JSON.parse(await readFile(resolve(bundle, 'resume.json'), 'utf8'));
const update = await run('prod_train', options.train_cli);
const after = JSON.parse(await readFile(resolve(bundle, 'resume.json'), 'utf8'));
if (before.next_step !== 1 || after.next_step !== 2 || after.consumed_tokens <= before.consumed_tokens) throw new Error('CLI must perform exactly one actual additional update');
update.resumeBefore = before; update.resumeAfter = after;
await run('extract', options.extract_cli);
const extracted = JSON.parse(await readFile(resolve(fixture, 'cli-extract-report.json'), 'utf8'));
assertCalls(extracted);
const authenticArgs = [...options.extract_cli];
authenticArgs[authenticArgs.indexOf('--bundle') + 1] = authenticOutput;
authenticArgs[authenticArgs.indexOf('--report') + 1] = resolve(fixture, 'authentic-cli-extract-report.json');
await run('extract', authenticArgs, 'authentic_converted_strict_load_and_extract');
assertCalls(JSON.parse(await readFile(resolve(fixture, 'authentic-cli-extract-report.json'), 'utf8')));
if (await hash(resolve(frozen, 'manifest.json')) !== plan.authentic_source.manifest_sha256) throw new Error('Frozen source manifest changed');
results.actualCalls = 12;
results.rawInputGoldLikelihood = 'unavailable: raw CLI input supplies no gold annotations; fixed gold D9 is checked in the native tests';
results.overall = 'PASS';
await writeFile(resultPath, JSON.stringify(results, null, 2) + '\n');
console.log(`PASS: actual public conversion, one additional train update and twelve-call extraction; ${resultPath}`);
} catch (error) {
  results.overall = 'FAIL';
  results.error = error.stack ?? String(error);
  await writeFile(resultPath, JSON.stringify(results, null, 2) + '\n');
  throw error;
}
