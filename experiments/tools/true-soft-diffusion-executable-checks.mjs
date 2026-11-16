#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const root = resolve(import.meta.dir, '../..');
const fixture = resolve(process.argv[2] ?? '');
if (!fixture.startsWith(resolve(root, '.agents') + '/')) throw new Error('Use a retained local .agents native smoke directory');
const report = JSON.parse(await readFile(resolve(fixture, 'report.json'), 'utf8'));
if (report.kind !== 'native_gpu_diffusion_smoke' || report.optimizer_updates !== 2 || report.reverse_calls !== 12)
  throw new Error('A completed real native GPU smoke is required');
const options = JSON.parse(await readFile(resolve(fixture, 'options.json'), 'utf8'));
const plan = JSON.parse(await readFile(resolve(root, 'experiments/results/H034-check-plan.json'), 'utf8'));
const binaries = resolve(process.env.CARGO_TARGET_DIR ?? '/home/heefoo/build-targets/diffusion-relation-extractor', 'debug');
const resultPath = resolve(root, 'experiments/results/H034-executable-checks.json');
const results = { entry: plan.entry, kind: 'actual_local_executable_correctness', fixture, attempts: [], overall: 'NOT_RUN' };
async function hash(path) {
  const digest = createHash('sha256');
  for await (const chunk of createReadStream(path)) digest.update(chunk);
  return digest.digest('hex');
}
async function run(name, args, suffix = name) {
  const binary = resolve(binaries, name);
  const record = { name, suffix, binary, binarySha256: await hash(binary), command: [binary, ...args], status: 'FAIL' };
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
results.optionsSha256 = await hash(resolve(fixture, 'options.json'));
results.trainingOptionsSha256 = await hash(resolve(fixture, 'train-options.json'));
results.documentSha256 = await hash(resolve(fixture, 'document.txt'));
results.nativeReportSha256 = await hash(resolve(fixture, 'report.json'));
const frozen = resolve(root, plan.authentic_source.path);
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
