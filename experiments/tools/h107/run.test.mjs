// run.sh on stand-in binaries, bundles, shards and lock files in a temporary directory; nothing real is read or run.
import { expect, test } from 'bun:test';
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';

const sha = text => createHash('sha256').update(text).digest('hex');
const RUN = join(import.meta.dir, 'run.sh');
// A stand-in eval_modes: writes the report it is asked for (one document, the shard's record) and logs its
// environment; with --replay-frames prints one replay line per frame file.
const BINARY = `#!/bin/bash
if [ "$1" = --replay-frames ]; then for f in "$2"/*.frame; do echo "{\\"kind\\":\\"replay_frame\\",\\"file\\":\\"$(basename "$f")\\"}"; done; exit 0; fi
while [ $# -gt 0 ]; do case "$1" in --output) out=$2; shift 2;; --cohort) cohort=$2; shift 2;; *) shift;; esac; done
echo "frames=\${DRE_TERMINAL_FRAMES:-none} profile=\${DRE_COMPONENT_PROFILE:-none} environment=\${H107_STAND_IN_ENVIRONMENT:-none} burn=$(cat burn.toml 2>/dev/null || echo none)" >&2
[ -n "\${DRE_TERMINAL_FRAMES:-}" ] && echo frame > "$DRE_TERMINAL_FRAMES/frame-00000.frame"
[ -n "\${STAND_IN_FAIL:-}" ] && exit 1
echo "{\\"cohort\\":\\"$cohort\\"}" > "$out"`;

function world({ budgetMinutes = 240, used = 0, ceiling = 160 } = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'h107-run-'));
  const file = (name, text, mode) => { const path = join(dir, name); mkdirSync(join(path, '..'), { recursive: true }); writeFileSync(path, text); if (mode) chmodSync(path, mode); return { path, sha256: sha(text) }; };
  const control = file('bin/control', BINARY, 0o755), candidate = file('bin/candidate', BINARY.replace('#!/bin/bash', '#!/bin/bash\n# candidate'), 0o755);
  for (const b of ['final-A', 'final-A-seed4']) { file(`${b}/model.bpk`, 'model'); file(`${b}/config.json`, b); }
  const shards = [];
  for (const [set, n] of [['decision', 3], ['cohort', 2]]) for (let i = 1; i <= n; i++) {
    const s = file(`shards/${set}-${i}.json`, `{"records":[{"id":"${set}-${i}"}]}`);
    shards.push({ set, index: i, file: `${set}-${i}.json`, sha256: s.sha256, id: `${set}-${i}`, record_sha256: sha(`${set}-${i}`) });
  }
  const list = file('shards/shards.json', JSON.stringify({ shards }));
  const deadlines = file('deadlines.json', '{}'), inventory = file('trusted.json', '{}');
  const budget = join(dir, 'budget.jsonl');
  if (used) writeFileSync(budget, JSON.stringify({ start: new Date(Date.now() - 3600e3).toISOString(), end: new Date(Date.now() - 600e3).toISOString(), minutes: used }) + '\n');
  const pins = file('pins.json', JSON.stringify({ entry: 'H107', wrapper_seconds: 60,
    binaries: { control: { ...control, source_commit: 'c'.repeat(40) }, candidate: { ...candidate, source_commit: 'd'.repeat(40) } },
    bundles: { final_a: { dir: join(dir, 'final-A'), model_sha256: sha('model'), config_sha256: sha('final-A') },
      seed4: { dir: join(dir, 'final-A-seed4'), model_sha256: sha('model'), config_sha256: sha('final-A-seed4') } },
    shards: { dir: join(dir, 'shards'), sha256: list.sha256 }, deadlines, trusted_inventory: inventory,
    locks: { runner: join(dir, 'runner.lock'), gpu: join(dir, 'gpu.lock') }, environment_file: file('env.sh', 'export H107_STAND_IN_ENVIRONMENT=sourced\n'),
    fusion_config: { dir: join(dir, 'fusion'), burn_toml_sha256: file('fusion/burn.toml', 'max_blocks=1').sha256, cubecl_toml_sha256: file('fusion/cubecl.toml', 'cache').sha256 },
    budget: { file: budget, minutes: budgetMinutes, shard_reserve_minutes: 10, test_ceiling_minutes: ceiling } }));
  return { dir, pins: pins.path, out: join(dir, 'out'), budget };
}
const run = (w, arm, set, env = {}) => Bun.spawnSync(['bash', RUN, w.pins, arm, set, w.out], { env: { ...process.env, DRE_SOURCE_COMMIT: 'f'.repeat(40), ...env } });
const read = path => JSON.parse(readFileSync(path, 'utf8'));

test('runs every shard of a set in order under the locks, records provenance and charges each shard', () => {
  const w = world();
  const r = run(w, 'control', 'decision');
  expect(r.exitCode).toBe(0);
  for (const i of ['01', '02', '03']) {
    const d = join(w.out, 'control-decision', i);
    expect(read(join(d, 'run.json')).exit).toBe(0);
    const p = read(join(d, 'provenance.json'));
    expect(p.environment).toBe(`CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1 DRE_TERMINAL_FRAMES=${d}/frames`);
    expect(p.args).toContain('--max-slots 256 --max-calls 320 --max-padded-tokens 1 --documents 1 --cohort');
    expect(p.args.endsWith('--gold-likelihood on --modes proposed --threads 1')).toBe(true);
    expect(existsSync(join(d, 'frames', 'frame-00000.frame'))).toBe(true);
  }
  const lines = readFileSync(w.budget, 'utf8').trim().split('\n').map(l => JSON.parse(l));
  expect(lines.length).toBe(3);
  expect(lines[0].entries).toEqual([{ entry: 'H107', test: 2 }]);
  // Candidate and cohort shards save no frames.
  expect(run(w, 'candidate', 'cohort').exitCode).toBe(0);
  expect(read(join(w.out, 'candidate-cohort', '01', 'provenance.json')).environment).not.toContain('DRE_TERMINAL_FRAMES');
  expect(readFileSync(join(w.out, 'candidate-cohort', '01', 'eval.err'), 'utf8')).toContain('frames=none profile=1 environment=sourced burn=max_blocks=1');
  expect(read(join(w.out, 'candidate-cohort', '01', 'provenance.json')).working_directory).toBe(join(w.dir, 'fusion'));
  // Replays read the control decision shards' frames.
  expect(run(w, 'replay_candidate', 'decision').exitCode).toBe(0);
  expect(readFileSync(join(w.out, 'replay_candidate-decision', '02', 'replay.jsonl'), 'utf8')).toContain('frame-00000.frame');
});

test('a done shard is never run again; a cut-off shard is marked terminated, not rerun', () => {
  const w = world();
  mkdirSync(join(w.out, 'candidate-decision', '02'), { recursive: true });
  expect(run(w, 'candidate', 'decision', { STAND_IN_FAIL: '' }).exitCode).toBe(0);
  expect(read(join(w.out, 'candidate-decision', '02', 'run.json')).terminated).toBe(true);
  expect(existsSync(join(w.out, 'candidate-decision', '02', 'provenance.json'))).toBe(false);
  const before = readFileSync(w.budget, 'utf8');
  expect(run(w, 'candidate', 'decision').exitCode).toBe(0);
  expect(readFileSync(w.budget, 'utf8')).toBe(before);
});

test('pauses when the rolling budget cannot hold a shard, and carries only unrun shards', () => {
  const w = world({ budgetMinutes: 240, used: 235 });
  expect(run(w, 'control_seed4', 'decision').exitCode).toBe(0);
  expect(read(join(w.out, 'control_seed4-decision', 'paused.json')).next_shard).toBe(1);
  expect(existsSync(join(w.out, 'control_seed4-decision', '01'))).toBe(false);
  // A line wholly outside the last 24 hours does not count.
  writeFileSync(w.budget, JSON.stringify({ start: '2020-01-01T00:00:00Z', end: '2020-01-01T04:00:00Z', minutes: 240 }) + '\n');
  expect(run(w, 'control_seed4', 'decision').exitCode).toBe(0);
  expect(existsSync(join(w.out, 'control_seed4-decision', 'paused.json'))).toBe(false);
  expect(read(join(w.out, 'control_seed4-decision', '03', 'run.json')).exit).toBe(0);
});

test('a failed shard is recorded with its exit and charged', () => {
  const w = world();
  expect(run(w, 'candidate', 'decision', { STAND_IN_FAIL: '1' }).exitCode).toBe(0);
  expect(read(join(w.out, 'candidate-decision', '01', 'run.json')).exit).toBe(1);
  expect(readFileSync(w.budget, 'utf8').trim().split('\n').length).toBe(3);
});

test('refuses changed pins and arms outside the registration', () => {
  const w = world();
  writeFileSync(join(w.dir, 'bin', 'candidate'), '#!/bin/bash\necho changed');
  expect(run(w, 'candidate', 'decision').exitCode).toBe(3);
  expect(readFileSync(join(w.out, 'candidate-decision', 'status.txt'), 'utf8')).toContain('candidate binary differs from its pin');
  writeFileSync(join(w.dir, 'final-A-seed4', 'config.json'), 'other');
  expect(run(w, 'control_seed4', 'decision').exitCode).toBe(3);
  expect(run(w, 'control_seed4', 'cohort').exitCode).toBe(2);
  expect(run(w, 'replay_control', 'cohort').exitCode).toBe(2);
  expect(run(w, 'all_t1', 'decision').exitCode).toBe(2);
  const shard = join(w.dir, 'shards', 'decision-2.json');
  writeFileSync(shard, 'changed');
  expect(run(w, 'control', 'decision').exitCode).toBe(0);
  expect(read(join(w.out, 'control-decision', '02', 'run.json')).refused).toBe('shard file differs from shards.json');
  writeFileSync(join(w.dir, 'env.sh'), 'export PATH=/elsewhere\n');
  expect(run(w, 'control', 'cohort').exitCode).toBe(3);
  expect(readFileSync(join(w.out, 'control-cohort', 'status.txt'), 'utf8')).toContain('environment file differs from its pin');
  writeFileSync(join(w.dir, 'env.sh'), 'export H107_STAND_IN_ENVIRONMENT=sourced\n');
  writeFileSync(join(w.dir, 'fusion', 'burn.toml'), 'max_blocks=5');
  expect(run(w, 'control', 'cohort').exitCode).toBe(3);
  expect(readFileSync(join(w.out, 'control-cohort', 'status.txt'), 'utf8')).toContain('burn.toml or cubecl.toml differs from its pin');
});

test('stops before a shard when the minutes charged to test 2 plus its reserve would pass the ceiling, in any window', () => {
  const line = (minutes, entry, test) => JSON.stringify({ start: '2020-01-01T00:00:00Z', end: '2020-01-01T01:00:00Z', minutes, entries: [{ entry, test }] });
  // Old lines outside any 24-hour window still count; charges to other entries or tests do not.
  const over = world();
  writeFileSync(over.budget, [line(100, 'H107', 2), line(500, 'H106', 0), line(500, 'H107', 1), line(50.5, 'H107', 2)].join('\n') + '\n');
  expect(run(over, 'control', 'decision').exitCode).toBe(0);
  expect(read(join(over.out, 'control-decision', 'paused.json'))).toMatchObject({ reason: 'test ceiling', charged_minutes: 150.5, ceiling_minutes: 160, next_shard: 1 });
  expect(existsSync(join(over.out, 'control-decision', '01'))).toBe(false);
  expect(run(over, 'candidate', 'cohort').exitCode).toBe(0);
  expect(read(join(over.out, 'candidate-cohort', 'paused.json')).reason).toBe('test ceiling');
  const under = world();
  writeFileSync(under.budget, [line(140, 'H107', 2), line(500, 'H106', 0)].join('\n') + '\n');
  expect(run(under, 'control', 'decision').exitCode).toBe(0);
  expect(existsSync(join(under.out, 'control-decision', 'paused.json'))).toBe(false);
  expect(read(join(under.out, 'control-decision', '03', 'run.json')).exit).toBe(0);
});
