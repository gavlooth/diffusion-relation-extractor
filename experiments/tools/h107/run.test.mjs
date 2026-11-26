// run.sh and run-all.sh on stand-in binaries, bundles, shards, lock files and a stand-in CubeCL environment in a
// temporary directory; nothing real is read or run.
import { expect, test } from 'bun:test';
import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { Database } from 'bun:sqlite';
import { DATABASE, encodeCbor } from './autotune-audit.mjs';

const sha = text => createHash('sha256').update(text).digest('hex');
const RUN = join(import.meta.dir, 'run.sh'), RUN_ALL = join(import.meta.dir, 'run-all.sh');
// A stand-in eval_modes: writes the report it is asked for and logs its environment and working directory's
// burn.toml; like CubeCL it adds an autotune entry (keyed by its --output or --replay-frames path, selection
// STAND_IN_SELECTION or 0) to the working directory's target/environment database and holds it open for
// STAND_IN_HOLD seconds; STAND_IN_TOUCH names a file it appends to; with --replay-frames prints one replay line per
// frame file.
const BINARY = `#!/bin/bash
python3 - "$@" <<'PY'
import sqlite3, sys
def text(s):
    b = s.encode(); return bytes([0x78, len(b)]) + b if len(b) >= 24 else bytes([0x60 + len(b)]) + b
import os
sel = int(os.environ.get('STAND_IN_SELECTION', '0'))
args = sys.argv[1:]
where = next(args[i + 1] for i, a in enumerate(args) if a in ('--output', '--replay-frames'))
key = bytes([0xa1]) + text('key') + text(where[-60:])
value = bytes([0xa2]) + text('fastest_index') + bytes([sel]) + text('results') + bytes([0x82]) + b''.join(
    bytes([0xa1]) + text('outcome') + bytes([0xa1]) + text('Ok') + bytes([0xa2]) + text('name') + text('k%d' % i) + text('index') + bytes([i]) for i in range(2))
c = sqlite3.connect('target/environment/${DATABASE}')
c.execute('insert or replace into entries values (?, ?, ?, 0)', ('autotune/0.11.1/device-0-0-cuda/stand-in', key, value)); c.commit()
import time; time.sleep(float(os.environ.get('STAND_IN_HOLD', '0')))
if os.environ.get('STAND_IN_TOUCH'): open(os.environ['STAND_IN_TOUCH'], 'a').write('x')
PY
if [ "$1" = --replay-frames ]; then for f in "$2"/*.frame; do echo "{\\"kind\\":\\"replay_frame\\",\\"file\\":\\"$(basename "$f")\\"}"; done; exit 0; fi
while [ $# -gt 0 ]; do case "$1" in --output) out=$2; shift 2;; --cohort) cohort=$2; shift 2;; *) shift;; esac; done
echo "frames=\${DRE_TERMINAL_FRAMES:-none} profile=\${DRE_COMPONENT_PROFILE:-none} environment=\${H107_STAND_IN_ENVIRONMENT:-none} burn=$(cat burn.toml 2>/dev/null || echo none)" >&2
[ -n "\${DRE_TERMINAL_FRAMES:-}" ] && echo frame > "$DRE_TERMINAL_FRAMES/frame-00000.frame"
[ -n "\${STAND_IN_FAIL:-}" ] && exit 1
echo "{\\"cohort\\":\\"$cohort\\"}" > "$out"`;

function world({ budgetMinutes = 240, used = 0, ceiling = 160, cohort = 2 } = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'h107-run-'));
  const file = (name, text, mode) => { const path = join(dir, name); mkdirSync(join(path, '..'), { recursive: true }); writeFileSync(path, text); if (mode) chmodSync(path, mode); return { path, sha256: sha(text) }; };
  const control = file('bin/control', BINARY, 0o755), candidate = file('bin/candidate', BINARY.replace('#!/bin/bash', '#!/bin/bash\n# candidate'), 0o755);
  for (const b of ['final-A', 'final-A-seed4']) { file(`${b}/model.bpk`, 'model'); file(`${b}/config.json`, b); }
  const seed4Manifest = file('final-A-seed4/manifest.json', '{}');
  const shards = [];
  for (const [set, n] of [['decision', 3], ['cohort', cohort]]) for (let i = 1; i <= n; i++) {
    const s = file(`shards/${set}-${i}.json`, `{"records":[{"id":"${set}-${i}"}]}`);
    shards.push({ set, index: i, file: `${set}-${i}.json`, sha256: s.sha256, id: `${set}-${i}`, record_sha256: sha(`${set}-${i}`) });
  }
  const list = file('shards/shards.json', JSON.stringify({ shards })), roster = file('shards/roster.json', '{}');
  const deadlines = file('deadlines.json', '{}'), inventory = file('trusted.json', '{}'), records = file('validation.jsonl', '{}\n');
  const h105 = [file('h105-1.json', '{}')];
  // The read-only master: burn.toml, cubecl.toml and a database with one autotune entry.
  const master = join(dir, 'kernel-env', 'base');
  mkdirSync(join(master, 'target', 'environment'), { recursive: true });
  writeFileSync(join(master, 'burn.toml'), 'max_blocks=1'); writeFileSync(join(master, 'cubecl.toml'), 'cache');
  const db = new Database(join(master, 'target', 'environment', DATABASE));
  db.exec('create table entries (namespace text not null, "key" blob not null, value blob not null, origin integer not null, primary key (namespace, "key"))');
  db.prepare('insert into entries values (?, ?, ?, 0)').run('autotune/0.11.1/device-0-0-cuda/matmul', encodeCbor({ key: 'snapshot' }),
    encodeCbor({ fastest_index: 1, results: [0, 1].map(i => ({ outcome: { Ok: { name: `m${i}`, index: i } } })) }));
  db.close();
  const files = Object.fromEntries(['burn.toml', 'cubecl.toml', `target/environment/${DATABASE}`].map(f => [f, sha(readFileSync(join(master, f)))]));
  Bun.spawnSync(['chmod', '-R', 'a-w', master]);
  const budget = join(dir, 'budget.jsonl');
  if (used) writeFileSync(budget, JSON.stringify({ start: new Date(Date.now() - 3600e3).toISOString(), end: new Date(Date.now() - 600e3).toISOString(), minutes: used }) + '\n');
  const pins = file('pins.json', JSON.stringify({ entry: 'H107', wrapper_seconds: 60, bun: process.execPath,
    binaries: { control: { ...control, source_commit: 'c'.repeat(40) }, candidate: { ...candidate, source_commit: 'd'.repeat(40) } },
    bundles: { final_a: { dir: join(dir, 'final-A'), model_sha256: sha('model'), config_sha256: sha('final-A') },
      seed4: { dir: join(dir, 'final-A-seed4'), model_sha256: sha('model'), config_sha256: sha('final-A-seed4'), manifest_sha256: seed4Manifest.sha256 } },
    shards: { dir: join(dir, 'shards'), sha256: list.sha256, roster_sha256: roster.sha256 }, deadlines, trusted_inventory: inventory, records,
    h105: { reports: h105 },
    locks: { runner: join(dir, 'runner.lock'), gpu: join(dir, 'gpu.lock') }, environment_file: file('env.sh', 'export H107_STAND_IN_ENVIRONMENT=sourced\n'),
    kernel_environment: { base: master, files },
    budget: { file: budget, minutes: budgetMinutes, shard_reserve_minutes: 10, test_ceiling_minutes: ceiling } }));
  return { dir, pins: pins.path, out: join(dir, 'out'), budget, master };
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
  expect(read(join(w.out, 'candidate-cohort', '01', 'provenance.json')).working_directory).toBe(join(w.out, 'candidate-cohort', 'kernel-environment'));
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
  Bun.spawnSync(['chmod', '-R', 'u+w', w.master]);
  writeFileSync(join(w.master, 'burn.toml'), 'max_blocks=5');
  expect(run(w, 'control', 'cohort').exitCode).toBe(3);
  expect(readFileSync(join(w.out, 'control-cohort', 'status.txt'), 'utf8')).toContain('kernel environment base differs from its pin');
  writeFileSync(join(w.master, 'burn.toml'), 'max_blocks=1'); writeFileSync(join(w.master, 'extra.toml'), '');
  expect(run(w, 'control', 'cohort').exitCode).toBe(3);
  expect(readFileSync(join(w.out, 'control-cohort', 'status.txt'), 'utf8').split('kernel environment base differs').length).toBe(3);
  expect(existsSync(join(w.out, 'control-cohort', 'kernel-environment'))).toBe(false);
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

test('each arm runs from its own fresh copy of the read-only master; shards of an arm share it; listings before and after', () => {
  const w = world();
  const masterDb = join(w.master, 'target', 'environment', DATABASE), masterHash = sha(readFileSync(masterDb));
  expect(run(w, 'control', 'cohort').exitCode).toBe(0);
  expect(run(w, 'candidate', 'cohort').exitCode).toBe(0);
  const env = arm => join(w.out, arm, 'kernel-environment');
  const rows = arm => { const db = new Database(join(env(arm), 'target', 'environment', DATABASE), { readonly: true }); const n = db.query('select count(*) as n from entries').get().n; db.close(); return n; };
  // The master's one entry plus one per shard, separately in each arm's copy; the master unchanged.
  expect([rows('control-cohort'), rows('candidate-cohort')]).toEqual([3, 3]);
  expect(sha(readFileSync(masterDb))).toBe(masterHash);
  const before = readFileSync(join(w.out, 'control-cohort', 'kernel-environment-before.txt'), 'utf8');
  expect(before).toContain(masterHash);
  const after = readFileSync(join(w.out, 'control-cohort', 'kernel-environment-after.txt'), 'utf8');
  expect(after).not.toContain(`${masterHash} `);
  expect(after).toContain('burn.toml');
  // A later invocation of the same arm keeps its copy (not restored) and appends another after-listing.
  expect(run(w, 'control', 'cohort').exitCode).toBe(0);
  expect(readFileSync(join(w.out, 'control-cohort', 'kernel-environment-before.txt'), 'utf8')).toBe(before);
  expect(readFileSync(join(w.out, 'control-cohort', 'kernel-environment-after.txt'), 'utf8').split('invocation').length).toBe(3);
});

test('run-all: gate with the read-only master and a fresh private copy, the arms in order, then the autotune audit', () => {
  const w = world();
  const all = (count, env = {}) => Bun.spawnSync(['bash', RUN_ALL, w.pins, w.out, String(count)], { env: { ...process.env, DRE_SOURCE_COMMIT: 'f'.repeat(40), ...env } });
  expect(all(0).exitCode).toBe(0);
  const gate = readFileSync(join(w.out, 'gate.txt'), 'utf8');
  expect(gate).toContain('entries with any write bit: 0');
  expect(gate).toContain('matches the manifest');
  expect(gate).toContain('GATE PASSED');
  expect(read(join(w.out, 'autotune-audit.json')).arms).toEqual({});
  const r = all(5);
  expect(r.exitCode).toBe(0);
  const audit = read(join(w.out, 'autotune-audit.json'));
  expect(Object.keys(audit.arms)).toEqual(['control-decision', 'control-cohort', 'replay_control-decision', 'replay_candidate-decision', 'candidate-decision']);
  expect(audit.arms['control-decision']).toMatchObject({ snapshot_keys: 1, end_keys: 4, snapshot_selections_retained: true });
  expect(audit.arms['control-decision'].added.length).toBe(3);
  // Control and candidate shards write different keys (their output paths), so every added key is arm-only.
  expect(audit.pairs['control-decision,candidate-decision'].only_first.length).toBe(3);
  expect(Object.keys(audit.pairs)).toEqual(['control-decision,candidate-decision', 'replay_control-decision,replay_candidate-decision']);
  // A writable master fails the gate; nothing starts.
  Bun.spawnSync(['chmod', 'u+w', join(w.master, 'burn.toml')]);
  expect(all(7).exitCode).toBe(3);
  expect(readFileSync(join(w.out, 'gate.txt'), 'utf8')).toContain('GATE FAILED: the master is writable');
  expect(existsSync(join(w.out, 'control_seed4-decision'))).toBe(false);
});

test('look.sh: both arms in the same chunks, interleaved, from separate fresh copies, then the audit', () => {
  const w = world({ cohort: 20 });
  const cache = join(w.dir, 'xdg'); mkdirSync(join(cache, 'cubecl'), { recursive: true }); writeFileSync(join(cache, 'cubecl', 'default.db'), 'global');
  const look = (out, env = {}) => Bun.spawnSync(['bash', join(import.meta.dir, 'look.sh'), w.pins, out],
    { env: { ...process.env, DRE_SOURCE_COMMIT: 'f'.repeat(40), XDG_CACHE_HOME: cache, STAND_IN_HOLD: '0.6', ...env } });
  const out = join(w.dir, 'look');
  const r = look(out);
  expect(r.exitCode).toBe(0);
  expect(existsSync(join(out, 'control', 'kernel-environment', 'Cargo.toml'))).toBe(true);
  expect(readFileSync(join(out, 'control', 'open-databases.txt'), 'utf8').trim()).toBe(join(out, 'control', 'kernel-environment', 'target', 'environment', DATABASE));
  expect(readFileSync(join(out, 'user-cache-before.txt'), 'utf8')).toContain(sha('global'));
  expect(readFileSync(join(out, 'status.txt'), 'utf8')).toContain('check passed');
  const manifest = read(join(out, 'manifest.json'));
  expect(manifest.chunks.map(c => c.ids)).toEqual([0, 1, 2, 3].map(c => [1, 2, 3, 4, 5].map(i => `cohort-${c * 5 + i}`)));
  const status = readFileSync(join(out, 'status.txt'), 'utf8');
  const starts = [...status.matchAll(/(\w+\/chunk-\d) start/g)].map(m => m[1]);
  expect(starts).toEqual(['control/chunk-1', 'candidate/chunk-1', 'control/chunk-2', 'candidate/chunk-2', 'control/chunk-3', 'candidate/chunk-3', 'control/chunk-4', 'candidate/chunk-4']);
  for (const s of starts) {
    expect(read(join(out, s, 'run.json')).exit).toBe(0);
    const p = read(join(out, s, 'provenance.json'));
    expect(p.args).toContain('--documents 5');
    expect(p.args).toContain('--gold-likelihood off');
    expect(p.working_directory).toBe(join(out, s.split('/')[0], 'kernel-environment'));
  }
  expect(readFileSync(join(out, 'control', 'chunk-1', 'eval.err'), 'utf8')).toContain('frames=none');
  const audit = read(join(out, 'autotune-audit.json'));
  expect(audit.arms.control).toMatchObject({ snapshot_keys: 1, end_keys: 5, snapshot_selections_retained: true });
  expect(audit.pairs['control,candidate'].only_first.length).toBe(4);
  const lines = readFileSync(w.budget, 'utf8').trim().split('\n').map(l => JSON.parse(l));
  expect(lines.length).toBe(8);
  expect(lines[0].entries).toEqual([{ entry: 'H107', test: 'owner_descriptive_check' }]);
}, 30000);

test('look.sh stops before any candidate process when the first control process touches the user cache', () => {
  const w = world({ cohort: 20 });
  const cache = join(w.dir, 'xdg'); mkdirSync(join(cache, 'cubecl'), { recursive: true }); writeFileSync(join(cache, 'cubecl', 'default.db'), 'global');
  const out = join(w.dir, 'look');
  const r = Bun.spawnSync(['bash', join(import.meta.dir, 'look.sh'), w.pins, out],
    { env: { ...process.env, DRE_SOURCE_COMMIT: 'f'.repeat(40), XDG_CACHE_HOME: cache, STAND_IN_HOLD: '0.6', STAND_IN_TOUCH: join(cache, 'cubecl', 'default.db') } });
  expect(r.exitCode).toBe(4);
  expect(readFileSync(join(out, 'status.txt'), 'utf8')).toContain('changed during the first process; stopped');
  expect(existsSync(join(out, 'candidate', 'chunk-1'))).toBe(false);
});
