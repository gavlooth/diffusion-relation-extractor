// Synthetic CubeCL-format databases only; no real environment is read.
import { expect, test } from 'bun:test';
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { Database } from 'bun:sqlite';
import { DATABASE, armAudit, decodeCbor, encodeCbor, pairAudit, readEnvironment } from './autotune-audit.mjs';

const NS = op => `autotune/0.11.1/device-0-0-cuda/${op}`;
const key = (m, n) => ({ key: { definition: { m, n, elem_lhs: { Float: 'F32' } }, analysis: { kind: 'InnerProd' } } });
const value = (index, names = ['gemm_None', 'matmul_simple', 'matmul_double']) => ({ fastest_index: index,
  results: names.map((name, i) => ({ outcome: { Ok: { name, index: i, computation: { mean: { secs: 0, nanos: 1000 + i } } } } })),
  bounds: null, limit: null });
const sha = p => createHash('sha256').update(readFileSync(p)).digest('hex');

// One environment directory holding a database with the given autotune entries and one compiled kernel.
function environment(root, name, entries, { wal = false } = {}) {
  const dir = join(root, name); mkdirSync(dir, { recursive: true });
  const live = join(root, `${name}-live`); mkdirSync(live, { recursive: true });
  const db = new Database(join(live, DATABASE));
  if (wal) db.exec('pragma journal_mode=wal; pragma wal_autocheckpoint=0;');
  db.exec('create table meta (k text primary key, v text not null); create table entries (namespace text not null, "key" blob not null, value blob not null, origin integer not null, primary key (namespace, "key"))');
  const insert = db.prepare('insert into entries values (?, ?, ?, 0)');
  insert.run('cuda/0.11.1/ptx', encodeCbor({ kernel: 1 }), encodeCbor({ ptx: 'x' }));
  for (const [op, k, v] of entries) insert.run(NS(op), encodeCbor(k), v instanceof Uint8Array ? v : encodeCbor(v));
  // Copied while the writer still holds it: the -wal holds the rows when wal is set.
  for (const suffix of ['', '-wal']) { try { copyFileSync(join(live, DATABASE + suffix), join(dir, DATABASE + suffix)); } catch {} }
  db.close();
  return dir;
}

test('CBOR round trip of the shapes the store writes', () => {
  const v = value(1);
  expect(decodeCbor(encodeCbor(v))).toEqual(v);
  expect(decodeCbor(Uint8Array.from([0xbf, 0x61, 0x61, 0x01, 0xff]))).toEqual({ a: 1 }); // indefinite map
  expect(decodeCbor(Uint8Array.from([0xf9, 0x3c, 0x00]))).toBe(1); // half float
  expect(() => decodeCbor(Uint8Array.from([0x82, 0x01]))).toThrow('truncated');
});

test('per arm: added, removed and changed keys with selections; snapshot selections retained or not', () => {
  const root = mkdtempSync(join(tmpdir(), 'h107-audit-')), master = join(root, 'master'); mkdirSync(master);
  const baseRows = [['matmul', key(1, 1), value(0)], ['matmul', key(2, 2), value(1)], ['reduce', key(3, 3), value(2)]];
  const base = readEnvironment(environment(root, 'base', baseRows), master);
  const kept = readEnvironment(environment(root, 'kept', [...baseRows, ['matmul', key(4, 4), value(2)]]), master);
  const k = armAudit(base, kept);
  expect(k.snapshot_selections_retained).toBe(true);
  expect(k.added).toEqual([{ operation: 'matmul', key: expect.stringContaining('"m":4'), selection: { fastest_index: 2, name: 'matmul_double' } }]);
  expect(k.removed).toEqual([]); expect(k.changed).toEqual([]);
  const moved = readEnvironment(environment(root, 'moved', [baseRows[0], ['matmul', key(2, 2), value(0)]]), master);
  const m = armAudit(base, moved);
  expect(m.snapshot_selections_retained).toBe(false);
  expect(m.changed.map(c => [c.base_selection.name, c.selection.name])).toEqual([['matmul_simple', 'gemm_None']]);
  expect(m.removed.map(r => r.operation)).toEqual(['reduce']);
});

test('pairs: common added keys compared, conflicts and arm-only keys named; undecodable values are unverifiable', () => {
  const root = mkdtempSync(join(tmpdir(), 'h107-audit-')), master = join(root, 'master'); mkdirSync(master);
  const baseRows = [['matmul', key(1, 1), value(0)]];
  const base = readEnvironment(environment(root, 'base', baseRows), master);
  const control = readEnvironment(environment(root, 'control', [...baseRows, ['matmul', key(5, 5), value(1)], ['reduce', key(6, 6), value(0)], ['matmul', key(7, 7), value(2)]]), master);
  const candidate = readEnvironment(environment(root, 'candidate', [...baseRows, ['matmul', key(5, 5), value(1)], ['reduce', key(6, 6), value(2)],
    ['leaf', key(8, 8), value(0)], ['matmul', key(9, 9), Uint8Array.from([0xa1, 0x61])]]), master);
  const p = pairAudit(base, control, candidate);
  expect(p.common_added_same_selection.map(r => r.operation)).toEqual(['matmul']);
  expect(p.conflicts).toEqual([expect.objectContaining({ operation: 'reduce', reason: 'different selection' })]);
  expect(p.only_first.map(r => r.operation)).toEqual(['matmul']);
  expect(p.only_second.map(r => r.operation).sort()).toEqual(['leaf', 'matmul']);
  expect(candidate.unverifiable).toEqual([expect.objectContaining({ operation: 'matmul', reason: expect.stringContaining('value') })]);
  expect(armAudit(base, candidate).snapshot_selections_retained).toBe(false);
});

test('reads rows held only in the -wal sidecar, never opens the source, and refuses the master or a held directory', () => {
  const root = mkdtempSync(join(tmpdir(), 'h107-audit-')), master = join(root, 'master'); mkdirSync(master);
  const dir = environment(root, 'wal', [['matmul', key(1, 1), value(1)]], { wal: true });
  const hashes = [DATABASE, `${DATABASE}-wal`].map(f => sha(join(dir, f)));
  const env = readEnvironment(dir, master);
  expect(env.autotune_entries).toBe(1);
  expect([DATABASE, `${DATABASE}-wal`].map(f => sha(join(dir, f)))).toEqual(hashes);
  const inside = environment(master, 'env', [['matmul', key(1, 1), value(0)]]);
  expect(() => readEnvironment(inside, master)).toThrow('master');
  const heldDir = environment(root, 'held', [['matmul', key(1, 1), value(0)]]);
  const open = new Database(join(heldDir, DATABASE), { readonly: true });
  expect(() => readEnvironment(heldDir, master)).toThrow('in use');
  open.close();
});
