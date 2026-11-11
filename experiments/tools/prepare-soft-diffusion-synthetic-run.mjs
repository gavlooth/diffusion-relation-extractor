#!/usr/bin/env bun
// H016 managed-pause preparation bridge. Uses existing runner lifecycle primitives only:
// executionContext (command/status/close), withProductionService, SERVICE, ROOT,
// budgetArithmetic, and the runner.lock O_EXCL protocol. External `timeout`/`flock`
// are invoked as commands, not re-implemented. Sequence: approved committed entry/source
// preflight -> isolated CPU compile (cap 3600, no GPU; preserve/reuse admitted target cache) ->
// runner.lock + budget gate -> managed USER-service pause (withProductionService: stop,
// idle-GPU check, harness under /tmp/dre-gpu.lock flock + timeout 300; ALWAYS resumes
// and charges budget, even when resume fails) -> offline adapter report generation.
// No model/build execution until independent approval and commit; review-ready only.
import { createHash } from 'node:crypto';
import { appendFile, mkdir, open, readFile, stat } from 'node:fs/promises';
import { resolve, join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { GPU_ENV, SERVICE, ROOT, budgetArithmetic, executionContext, withProductionService } from './runner.mjs';
import { validateEntryFile } from './validate-entry.mjs';
import { prepare as prepareReports } from './prepare-soft-diffusion-synthetic.mjs';

const sha = value => createHash('sha256').update(value).digest('hex');
const TEST_FILTER = 'triplet_head::tests::gpu_soft_diffusion_synthetic';
const COMPILE_CAP_SECONDS = 3600;
const RUN_CAP_SECONDS = 300;
const TOTAL_PAUSE_MINUTES = 10;
const DAILY_CAP_MINUTES = 240;
const GPU_LOCK = '/tmp/dre-gpu.lock';

export function selectHarnessBinary(cargoJson) {
  const executables = [];
  for (const line of String(cargoJson).split('\n')) {
    if (!line.trim() || !line.startsWith('{')) continue;
    let artifact;
    try { artifact = JSON.parse(line); } catch { continue; }
    if (artifact?.reason === 'compiler-artifact' && artifact.executable && artifact.profile?.test === true
      && artifact.target?.name === 'dre_relations' && artifact.target.kind?.includes('lib')) executables.push(artifact.executable);
  }
  const match = executables[0];
  if (!match) throw Error('no compiled dre-relations test executable found in cargo JSON');
  return match;
}

export async function prepareRun({ source, entryPath, probeRoot, fixturePath, outputPath }) {
  const sourceRoot = resolve(source);
  const probeAbs = resolve(probeRoot);
  const probeParent = dirname(probeAbs);
  // 0. approved committed entry/source preflight BEFORE compiling
  const { entry, commit } = await validateEntryFile(resolve(entryPath));
  if (entry.id !== 'H016-synthetic-soft-denoising' || entry.review.status !== 'approved' || entry.tests?.[0]?.tier !== 2) throw Error('H016 registration not approved for synthetic execution');
  const sourceCommit = (await Bun.$`git -C ${sourceRoot} rev-parse HEAD`.text()).trim();
  if (sourceCommit !== commit) throw Error(`source checkout HEAD ${sourceCommit} does not match registered entry commit ${commit}`);
  process.chdir(sourceRoot); // executionContext({directory}) sets LOG dir, not cwd: keep isolated cubecl.toml true cwd
  try { await readFile('cubecl.toml'); } catch { throw Error(`source checkout lacks cubecl.toml: ${sourceRoot}`); }
  try { await stat(probeAbs); throw Error(`probe output path already exists: ${probeAbs}`); } catch (error) { if (error.code !== 'ENOENT') throw error; }
  const logsDir = join(probeParent, 'logs');
  await mkdir(logsDir, { recursive: true });
  const ctx = executionContext();
  try {
    // 1. isolated CPU compile BEFORE pausing (no GPU/model execution)
    const compile = await ctx.command(['timeout', '--kill-after=15s', String(COMPILE_CAP_SECONDS), 'taskset', '-c', '0-4,10-14', 'cargo', 'test', '--release', '--locked', '--features', 'cuda', '-p', 'dre-relations', '--lib', '--no-run', '--message-format=json'],
      { directory: logsDir, name: 'compile' });
    const jsonText = await readFile(join(logsDir, 'compile.stdout.log'), 'utf8');
    const harnessBinary = selectHarnessBinary(jsonText);
    const harness_sha256 = sha(await readFile(harnessBinary));
    // 2. runner.lock (same O_EXCL protocol as runner main) + budget gate
    const lockPath = join(ROOT, 'runner.lock');
    let lock;
    try { lock = await open(lockPath, 'wx'); }
    catch (error) { if (error.code === 'EEXIST') throw Error(`Another batch owns ${lockPath}; inspect its pid before removing a stale lock`); throw error; }
    try {
      let historyText;
      try { historyText = await readFile(join(ROOT, 'budget.jsonl'), 'utf8'); }
      catch (error) { if (error.code !== 'ENOENT') throw error; historyText = ''; }
      const history = [];
      for (const line of historyText.split('\n')) if (line.trim()) { try { history.push(JSON.parse(line)); } catch { throw Error('budget.jsonl malformed'); } }
      const budget = budgetArithmetic(history, TOTAL_PAUSE_MINUTES, DAILY_CAP_MINUTES);
      if (!budget.allowed) throw Error(`Batch refused: ${budget.arithmetic}`);
      await lock.writeFile(`${JSON.stringify({ pid: process.pid, start: new Date().toISOString(), batch: 'H016-synthetic' })}\n`);
      // 3. managed pause via existing runner service helper (verifies active resume, records pause even if resume fails)
      const pauseStart = Date.now();
      const recordPause = (start, end) => appendFile(join(ROOT, 'budget.jsonl'), `${JSON.stringify({ start: new Date(start).toISOString(), end: new Date(end).toISOString(), minutes: (end - start) / 60_000, entries: [{ entry: 'H016-synthetic-soft-denoising', test: 0 }] })}\n`);
      await withProductionService(ctx.status, false, async () => {
        const gpuCheck = Bun.spawnSync(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], { stdout: 'pipe', stderr: 'pipe' });
        const ownerOut = gpuCheck.stdout.toString().trim();
        if (gpuCheck.exitCode !== 0 || ownerOut) throw Error(`GPU check failed (exit=${gpuCheck.exitCode}): ${gpuCheck.stderr.toString().slice(0, 400)}${ownerOut ? ` owners=[${ownerOut.slice(0, 200)}]` : ''}`);
        await ctx.command(['taskset', '-c', '5-9,15-19', 'flock', '-n', GPU_LOCK, 'timeout', '--kill-after=15s', String(RUN_CAP_SECONDS), 'env',
          'DRE_TEST_GPU=1', `DRE_SOFT_DIFFUSION_PROBE_OUTPUT=${probeAbs}`,
          harnessBinary, TEST_FILTER, '--exact', '--ignored', '--nocapture', '--test-threads=1'],
          { directory: logsDir, name: 'probe', gpu: true,
            gpuEnvironment: { ...GPU_ENV, RUST_MIN_STACK: '16777216' } });

      }, recordPause);
      const pauseMinutes = (Date.now() - pauseStart) / 60_000;
      if (pauseMinutes > TOTAL_PAUSE_MINUTES) throw Error(`measured wall pause exceeded the 10-minute reservation (${pauseMinutes.toFixed(2)} min); resume and budget charge were already recorded by withProductionService`);

      let probeTiming = null;
      try { probeTiming = JSON.parse(await readFile(join(logsDir, 'probe.timing.json'), 'utf8')); } catch {}
      const reports = await prepareReports(entryPath, probeAbs, { harnessBinary, source_commit: sourceCommit, fixturePath, outputPath });
      return { entry_commit: commit, sourceCommit, harnessBinary, harness_sha256, probeRoot: probeAbs, probeTiming, pause_minutes: pauseMinutes, ...reports };
    } finally {
      await lock.close();
      try { await Bun.$`rm -f ${lockPath}`; } catch {}
    }
  } finally {
    ctx.close();
  }
}

if (import.meta.main) {
  const args = process.argv.slice(2);
  const opt = flag => { const i = args.indexOf(flag); return i >= 0 && args[i + 1] ? args[i + 1] : null; };
  if (!opt('--source') || !opt('--entry')) throw Error('Usage: bun prepare-soft-diffusion-synthetic-run.mjs --source /abs/checkout --entry /abs/ledger/H016-....json [--probe-root OUT] [--fixture PATH] [--output REPORTS]');
  const probeRoot = opt('--probe-root') ?? '/home/christos/dre-scratch/experiments/H016-synthetic-soft-denoising/probe';
  const outputPath = opt('--output') ?? '/home/christos/dre-scratch/experiments/H016-synthetic-soft-denoising/reports';
  const fixturePath = opt('--fixture') ?? resolve(dirname(fileURLToPath(import.meta.url)), '../..', 'crates/dre-relations/tests/fixtures/soft_diffusion_synthetic.json');
  prepareRun({ source: opt('--source'), entryPath: opt('--entry'), probeRoot, fixturePath, outputPath })
    .then(({ sourceCommit, harnessBinary, harness_sha256, probeRoot: out, probeTiming, pause_minutes }) => console.log(JSON.stringify({ ok: true, sourceCommit, harnessBinary, harness_sha256, probeRoot: out, probeTiming, pause_minutes })))
    .catch(error => { console.error(error.message); process.exitCode = 1; });
}
