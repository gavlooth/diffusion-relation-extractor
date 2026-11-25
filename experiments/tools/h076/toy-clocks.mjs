#!/usr/bin/env bun
// H076 tier 1: run the round-4 toy under both seeds, then the tier's decision. Stdout carries only the decision JSON.
// Usage: bun experiments/tools/h076/toy-clocks.mjs ENTRY REPORTS_DIR
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';

const [entry, reportsDir] = Bun.argv.slice(2);
if (!entry || !reportsDir) throw new Error('usage: toy-clocks.mjs ENTRY REPORTS_DIR');
await mkdir(reportsDir, { recursive: true });
const toy = join(import.meta.dir, '..', '..', 'slots_born_toy', 'check-round4.ts');
for (const seed of [20261125, 20261126]) {
  // The toy prints its run time on stdout; pass it to stderr so stdout stays the decision JSON alone.
  const run = Bun.spawnSync([process.execPath, toy, 'round4', String(seed), join(reportsDir, `toy-seed-${seed}.json`)],
    { stdout: 'pipe', stderr: 'inherit' });
  process.stderr.write(run.stdout);
  if (run.exitCode !== 0) throw new Error(`toy seed ${seed} failed: exit ${run.exitCode}`);
}
const decide = Bun.spawnSync([process.execPath, join(import.meta.dir, 'decide.mjs'), entry, '0', reportsDir], { stdout: 'inherit', stderr: 'inherit' });
if (decide.exitCode !== 0) throw new Error(`decision failed: exit ${decide.exitCode}`);
