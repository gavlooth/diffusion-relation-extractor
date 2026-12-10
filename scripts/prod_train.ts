#!/usr/bin/env bun
// Start prod_train the documented way (docs/integration_suite.md): from this source's Rust directory rust/, so
// burn.toml (fusion beam search max_blocks = 1) and cubecl.toml (compilation cache, size-match
// memory) apply, on the fast cores 5-9,15-19, with the runner's GPU environment and a 16 MiB
// stack. The caller holds runner.lock (and the GPU lock) as for any other CUDA run.
//
//   bun scripts/prod_train.ts [--trainer PATH] PROD_TRAIN_ARGS...
//
// The trainer defaults to this source's release build ($CARGO_TARGET_DIR or rust/target/).
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { GPU_ENV } from '../experiments/tools/runner.mjs';

const FAST_CORES = '5-9,15-19';
const source = resolve(dirname(import.meta.path), '..', 'rust');
for (const file of ['burn.toml', 'cubecl.toml']) {
  if (!existsSync(join(source, file))) throw new Error(`${file} missing from the Rust directory ${source}`);
}
let args = process.argv.slice(2);
let trainer = join(resolve(source, process.env.CARGO_TARGET_DIR ?? 'target'), 'release', 'prod_train');
if (args[0] === '--trainer') {
  if (args[1] === undefined) throw new Error('--trainer needs a path');
  trainer = resolve(args[1]);
  args = args.slice(2);
}
if (!existsSync(trainer)) throw new Error(`trainer not found: ${trainer}`);

const child = spawn('taskset', ['-c', FAST_CORES, trainer, ...args], {
  cwd: source, stdio: 'inherit',
  env: { ...process.env, ...GPU_ENV, RUST_MIN_STACK: '16777216', RUST_BACKTRACE: process.env.RUST_BACKTRACE ?? '1' },
});
for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP'] as const) process.on(signal, () => child.kill(signal));
child.once('error', error => { console.error(error.message); process.exit(1); });
child.once('exit', (code, signal) => process.exit(code ?? (signal ? 128 : 1)));
