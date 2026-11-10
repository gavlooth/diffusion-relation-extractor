#!/usr/bin/env bun
// Runs one diagnostic GPU command (an eval_modes report or a feature export) inside a
// production-training pause. Diagnostics measure where quality is lost; they never decide
// an experiment. Shares the runner's lock, GPU lock, rolling pause budget and restart path.
//   diagnostic-eval.mjs --log-dir DIR --minutes N --purpose TEXT -- COMMAND ARG...
import { appendFile, mkdir, open, readFile, rm } from 'node:fs/promises';
import { isAbsolute, join } from 'node:path';
import { GPU_ENV, ROOT, SERVICE, budgetArithmetic, executionContext, withProductionService } from './runner.mjs';

const DAILY_PAUSE_MINUTES = 240;
const DIAGNOSTIC_MEMORY_LIMIT_BYTES = '16000000000';
const fail = message => { throw new Error(message); };

export function parseDiagnosticArgs(args) {
  const split = args.indexOf('--');
  if (split < 0 || split === args.length - 1) fail('a command must follow --');
  const options = {}, flags = new Set(['--log-dir', '--minutes', '--purpose']);
  const own = args.slice(0, split);
  for (let i = 0; i < own.length; i += 2) {
    if (!flags.has(own[i]) || own[i + 1] === undefined || Object.hasOwn(options, own[i])) fail(`invalid or duplicate option ${own[i]}`);
    options[own[i]] = own[i + 1];
  }
  for (const flag of flags) if (!options[flag]) fail(`${flag} is required`);
  if (!isAbsolute(options['--log-dir'])) fail('--log-dir must be absolute');
  const command = args.slice(split + 1);
  if (!isAbsolute(command[0])) fail('the command must be an absolute path');
  const minutes = Number(options['--minutes']);
  if (!Number.isFinite(minutes) || minutes <= 0) fail('--minutes must be positive');
  return { logDirectory: options['--log-dir'], minutes, purpose: options['--purpose'], command };
}

export async function main(args = process.argv.slice(2)) {
  const options = parseDiagnosticArgs(args);
  const budgetFile = join(ROOT, 'budget.jsonl');
  const history = (await readFile(budgetFile, 'utf8').catch(error => error.code === 'ENOENT' ? '' : Promise.reject(error)))
    .split('\n').filter(Boolean).map(line => JSON.parse(line));
  const budget = budgetArithmetic(history, options.minutes, DAILY_PAUSE_MINUTES);
  console.log(budget.arithmetic);
  if (!budget.allowed) fail('pause budget exceeded');
  await mkdir(options.logDirectory, { recursive: true });
  const lockPath = join(ROOT, 'runner.lock');
  const lock = await open(lockPath, 'wx');
  const context = executionContext();
  try {
    await lock.writeFile(`${JSON.stringify({ pid: process.pid, start: new Date().toISOString(), diagnostic: options.purpose })}\n`);
    const command = ['timeout', '--kill-after=30', String(Math.ceil(options.minutes * 60)), 'flock', '--wait', '300', '/tmp/dre-gpu.lock',
      ...options.command];
    await withProductionService(context.status, false,
      () => context.command(command, { directory: options.logDirectory, name: 'diagnostic', gpu: true,
        gpuEnvironment: { ...GPU_ENV, DRE_CUDA_MEMORY_LIMIT_BYTES: DIAGNOSTIC_MEMORY_LIMIT_BYTES } }),
      (start, end) => appendFile(budgetFile, `${JSON.stringify({ start: new Date(start).toISOString(), end: new Date(end).toISOString(),
        minutes: (end - start) / 60_000, entries: [], purpose: `diagnostic: ${options.purpose}` })}\n`));
    console.log(`diagnostic finished; ${SERVICE} restarted`);
  } finally {
    context.close();
    await lock.close();
    await rm(lockPath);
  }
}

if (import.meta.main) main().catch(error => { console.error(`diagnostic-eval: ${error.message}`); process.exitCode = 1; });
