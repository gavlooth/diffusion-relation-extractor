#!/usr/bin/env bun
// Runs one diagnostic eval_modes report inside a production-training pause.
// Diagnostics measure where quality is lost; they never decide an experiment.
// Shares the runner's lock, GPU lock, rolling pause budget and restart path.
import { appendFile, mkdir, open, readFile, rm, stat } from 'node:fs/promises';
import { dirname, isAbsolute, join } from 'node:path';
import { GPU_ENV, ROOT, SERVICE, budgetArithmetic, executionContext, withProductionService } from './runner.mjs';

const DAILY_PAUSE_MINUTES = 240;
const EVAL_MEMORY_LIMIT_BYTES = '16000000000';
const fail = message => { throw new Error(message); };

export function parseDiagnosticArgs(args) {
  const options = {};
  const flags = new Set(['--bundle', '--eval', '--output', '--documents', '--modes', '--minutes', '--purpose']);
  for (let i = 0; i < args.length; i += 2) {
    if (!flags.has(args[i]) || args[i + 1] === undefined || Object.hasOwn(options, args[i])) fail(`invalid or duplicate option ${args[i]}`);
    options[args[i]] = args[i + 1];
  }
  for (const flag of flags) if (!options[flag]) fail(`${flag} is required`);
  for (const flag of ['--bundle', '--eval', '--output']) if (!isAbsolute(options[flag])) fail(`${flag} must be absolute`);
  if (!['54', '216', '1000'].includes(options['--documents'])) fail('--documents must be 54, 216 or 1000');
  if (!['all', 'proposed'].includes(options['--modes'])) fail('--modes must be all or proposed');
  const minutes = Number(options['--minutes']);
  if (!Number.isFinite(minutes) || minutes <= 0) fail('--minutes must be positive');
  return { bundle: options['--bundle'], evaluator: options['--eval'], output: options['--output'], documents: options['--documents'],
    modes: options['--modes'], minutes, purpose: options['--purpose'] };
}

export async function main(args = process.argv.slice(2)) {
  const options = parseDiagnosticArgs(args);
  try { await stat(options.output); fail(`refusing to overwrite ${options.output}`); }
  catch (error) { if (error.code !== 'ENOENT') throw error; }
  const budgetFile = join(ROOT, 'budget.jsonl');
  const history = (await readFile(budgetFile, 'utf8').catch(error => error.code === 'ENOENT' ? '' : Promise.reject(error)))
    .split('\n').filter(Boolean).map(line => JSON.parse(line));
  const budget = budgetArithmetic(history, options.minutes, DAILY_PAUSE_MINUTES);
  console.log(budget.arithmetic);
  if (!budget.allowed) fail('pause budget exceeded');
  const directory = dirname(options.output);
  await mkdir(directory, { recursive: true });
  const lockPath = join(ROOT, 'runner.lock');
  const lock = await open(lockPath, 'wx');
  const context = executionContext();
  try {
    await lock.writeFile(`${JSON.stringify({ pid: process.pid, start: new Date().toISOString(), diagnostic: options.purpose })}\n`);
    const timeoutSeconds = String(Math.ceil(options.minutes * 60));
    const command = ['timeout', '--kill-after=30', timeoutSeconds, 'flock', '--wait', '300', '/tmp/dre-gpu.lock',
      options.evaluator, '--bundle', options.bundle, '--output', options.output, '--documents', options.documents,
      '--modes', options.modes, '--bootstrap', '200', '--threads', '1'];
    await withProductionService(context.status, false,
      () => context.command(command, { directory, name: 'diagnostic-eval', gpu: true,
        gpuEnvironment: { ...GPU_ENV, DRE_CUDA_MEMORY_LIMIT_BYTES: EVAL_MEMORY_LIMIT_BYTES } }),
      (start, end) => appendFile(budgetFile, `${JSON.stringify({ start: new Date(start).toISOString(), end: new Date(end).toISOString(),
        minutes: (end - start) / 60_000, entries: [], purpose: `diagnostic: ${options.purpose}` })}\n`));
    console.log(`diagnostic report written: ${options.output}; ${SERVICE} restarted`);
  } finally {
    context.close();
    await lock.close();
    await rm(lockPath);
  }
}

if (import.meta.main) main().catch(error => { console.error(`diagnostic-eval: ${error.message}`); process.exitCode = 1; });
