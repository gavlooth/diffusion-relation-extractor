#!/usr/bin/env bun
// H107 autotune audit (tests[2].run_configuration.autotune_audit): read-only comparison of CubeCL environment
// databases (target/environment/*.db with their -wal sidecar). The store is an SQLite-format database with a table
// entries(namespace TEXT, key BLOB, value BLOB, origin INTEGER); autotune namespaces are 'autotune/<version>/<device>/
// <operation>', their keys and values CBOR. A value holds fastest_index and the timed results, each with its index and
// kernel name; the selection of a key is (fastest_index, the name of the result with that index).
// Safety: a database is never opened in place. The tool refuses a directory equal to or inside --master, and a
// directory any process holds a file of open (/proc/*/fd); it copies the database and its -wal into a private temporary
// directory, opens the copy, and deletes it. The source files' sha256 are compared before and after.
// Readings, per arm against the base snapshot: logical keys added, removed and changed (selection differs), with their
// selections; every snapshot key's selection retained or not. Per compared pair of arms (e.g. control and candidate
// extraction, control and candidate replay): selections of keys both added, conflicts, and keys only one added, by
// operation and shape. A value that does not decode to a selection is listed as unverifiable, never guessed.
// Usage: bun experiments/tools/h107/autotune-audit.mjs --master DIR --base ENV_DIR --arm NAME=ENV_DIR ... [--compare A,B ...]
//   (ENV_DIR holds default-dre-cuda-ieee-f32-v1.db; the result JSON goes to stdout)
import { copyFileSync, existsSync, mkdtempSync, readdirSync, readFileSync, readlinkSync, realpathSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, sep } from 'node:path';
import { createHash } from 'node:crypto';
import { Database } from 'bun:sqlite';

export const DATABASE = 'default-dre-cuda-ieee-f32-v1.db';
const sha = path => createHash('sha256').update(readFileSync(path)).digest('hex');

// Minimal CBOR (RFC 8949) for what the store writes: integers, byte and text strings, arrays, maps, tags, simple
// values and floats, definite and indefinite lengths.
export function decodeCbor(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 0;
  const length = info => {
    if (info < 24) return info;
    if (info === 24) return view.getUint8(at++);
    if (info === 25) { const v = view.getUint16(at); at += 2; return v; }
    if (info === 26) { const v = view.getUint32(at); at += 4; return v; }
    if (info === 27) { const v = view.getBigUint64(at); at += 8; return v <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(v) : v; }
    if (info === 31) return -1;
    throw new Error(`cbor: reserved length ${info}`);
  };
  const item = () => {
    if (at >= bytes.length) throw new Error('cbor: truncated');
    const head = view.getUint8(at++), major = head >> 5, info = head & 31;
    if (major === 7) {
      if (info === 20) return false; if (info === 21) return true; if (info === 22) return null; if (info === 23) return undefined;
      if (info === 25) { const h = view.getUint16(at); at += 2; const e = (h >> 10) & 31, m = h & 1023, s = h >> 15 ? -1 : 1;
        return s * (e === 0 ? m * 2 ** -24 : e === 31 ? (m ? NaN : Infinity) : (m + 1024) * 2 ** (e - 25)); }
      if (info === 26) { const v = view.getFloat32(at); at += 4; return v; }
      if (info === 27) { const v = view.getFloat64(at); at += 8; return v; }
      if (info === 31) return BREAK;
      if (info < 24) return { simple: info };
      throw new Error(`cbor: simple ${info}`);
    }
    const n = length(info);
    if (major === 0) return n;
    if (major === 1) return typeof n === 'bigint' ? -1n - n : -1 - n;
    if (major === 2 || major === 3) {
      const chunks = [];
      if (n === -1) { for (let c; (c = item()) !== BREAK;) chunks.push(c); return major === 2 ? Buffer.concat(chunks.map(c => Buffer.from(c))) : chunks.join(''); }
      const slice = bytes.subarray(at, at + n); at += n;
      return major === 2 ? Buffer.from(slice) : new TextDecoder('utf-8', { fatal: true }).decode(slice);
    }
    if (major === 4) { const out = []; if (n === -1) { for (let x; (x = item()) !== BREAK;) out.push(x); } else for (let i = 0; i < n; i++) out.push(item()); return out; }
    if (major === 5) {
      const out = {};
      const pair = () => { const k = item(); if (k === BREAK) return false; out[typeof k === 'string' ? k : JSON.stringify(canonical(k))] = item(); return true; };
      if (n === -1) { while (pair()); } else for (let i = 0; i < n; i++) pair();
      return out;
    }
    if (major === 6) return { tag: n, value: item() };
    throw new Error(`cbor: major ${major}`);
  };
  const value = item();
  if (at !== bytes.length) throw new Error(`cbor: ${bytes.length - at} trailing bytes`);
  return value;
}
const BREAK = Symbol('break');
// JSON-safe canonical form: map keys sorted, byte strings as hex, big integers as strings.
export function canonical(v) {
  if (Buffer.isBuffer(v) || v instanceof Uint8Array) return { bytes: Buffer.from(v).toString('hex') };
  if (typeof v === 'bigint') return v.toString();
  if (Array.isArray(v)) return v.map(canonical);
  if (v && typeof v === 'object') return Object.fromEntries(Object.keys(v).sort().map(k => [k, canonical(v[k])]));
  return v;
}

// Minimal CBOR encoder (definite lengths), for synthetic databases.
export function encodeCbor(v) {
  const out = [];
  const head = (major, n) => {
    if (n < 24) out.push((major << 5) | n);
    else if (n < 256) out.push((major << 5) | 24, n);
    else if (n < 65536) out.push((major << 5) | 25, n >> 8, n & 255);
    else out.push((major << 5) | 26, (n >>> 24) & 255, (n >> 16) & 255, (n >> 8) & 255, n & 255);
  };
  const put = x => {
    if (x === false) out.push(0xf4); else if (x === true) out.push(0xf5); else if (x === null) out.push(0xf6);
    else if (typeof x === 'number' && Number.isInteger(x)) { if (x >= 0) head(0, x); else head(1, -1 - x); }
    else if (typeof x === 'number') { const b = Buffer.alloc(8); b.writeDoubleBE(x); out.push(0xfb, ...b); }
    else if (typeof x === 'string') { const b = Buffer.from(x, 'utf8'); head(3, b.length); out.push(...b); }
    else if (Buffer.isBuffer(x)) { head(2, x.length); out.push(...x); }
    else if (Array.isArray(x)) { head(4, x.length); x.forEach(put); }
    else { const keys = Object.keys(x); head(5, keys.length); for (const k of keys) { put(k); put(x[k]); } }
  };
  put(v);
  return Uint8Array.from(out);
}

function openHandles(dir) {
  if (!existsSync('/proc')) throw new Error('cannot check open handles without /proc');
  const real = realpathSync(dir), held = [];
  for (const pid of readdirSync('/proc').filter(p => /^\d+$/.test(p))) {
    let fds; try { fds = readdirSync(`/proc/${pid}/fd`); } catch { continue; }
    for (const fd of fds) { let target; try { target = readlinkSync(`/proc/${pid}/fd/${fd}`); } catch { continue; }
      if (target === real || target.startsWith(real + sep)) held.push(`${pid}:${target}`); }
  }
  return held;
}

// The autotune entries of one environment directory, read from a private copy.
export function readEnvironment(dir, master) {
  const real = realpathSync(dir), masterReal = realpathSync(master);
  if (real === masterReal || real.startsWith(masterReal + sep)) throw new Error(`${dir} is the master or inside it; audit a copy`);
  const held = openHandles(dir);
  if (held.length) throw new Error(`${dir} is in use: ${held.slice(0, 3).join(', ')}`);
  const sources = [DATABASE, `${DATABASE}-wal`].map(name => join(dir, name)).filter(existsSync);
  if (!sources.length || !sources[0].endsWith(DATABASE)) throw new Error(`${dir} holds no ${DATABASE}`);
  const before = Object.fromEntries(sources.map(p => [p, sha(p)]));
  const scratch = mkdtempSync(join(tmpdir(), 'h107-autotune-audit-'));
  try {
    for (const p of sources) copyFileSync(p, join(scratch, p.slice(dir.length).replace(/^\/+/, '')));
    const db = new Database(join(scratch, DATABASE));
    const integrity = db.query('pragma integrity_check').all().map(r => Object.values(r)[0]);
    const rows = db.query("select namespace, key, value from entries where namespace like 'autotune/%'").all();
    const kernels = db.query("select count(*) as n from entries where namespace not like 'autotune/%' and namespace not like 'records/%' and namespace not like 'throughput/%'").get().n;
    db.close();
    const after = Object.fromEntries(sources.map(p => [p, sha(p)]));
    if (JSON.stringify(before) !== JSON.stringify(after)) throw new Error(`${dir} changed while it was audited`);
    const entries = new Map(), unverifiable = [];
    for (const { namespace, key, value } of rows) {
      const operation = namespace.split('/').slice(3).join('/');
      let keyText;
      try { keyText = JSON.stringify(canonical(decodeCbor(new Uint8Array(key)))); }
      catch (e) { keyText = JSON.stringify({ undecodable_key_sha256: createHash('sha256').update(key).digest('hex') }); unverifiable.push({ operation, key: keyText, reason: `key: ${e.message}` }); }
      let selection = null;
      try {
        const v = decodeCbor(new Uint8Array(value));
        // Each result is {outcome: {Ok: {name, index, computation}}} or an error outcome without a timing.
        const index = v?.fastest_index;
        const timed = Array.isArray(v?.results) ? v.results.flatMap(r => r?.outcome?.Ok ? [r.outcome.Ok] : []) : [];
        const chosen = timed.filter(r => r.index === index);
        if (!Number.isInteger(index) || chosen.length !== 1 || typeof chosen[0].name !== 'string') throw new Error('no single timed result with the fastest_index');
        selection = { fastest_index: index, name: chosen[0].name };
      } catch (e) { unverifiable.push({ operation, key: keyText, reason: `value: ${e.message}` }); }
      entries.set(`${namespace}\u0000${keyText}`, { namespace, operation, key: keyText, selection });
    }
    return { dir, files: before, integrity, compiled_kernel_entries: kernels, autotune_entries: entries.size, entries, unverifiable };
  } finally { rmSync(scratch, { recursive: true, force: true }); }
}

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const row = e => ({ operation: e.operation, key: e.key, selection: e.selection });

export function armAudit(base, arm) {
  const added = [], removed = [], changed = [];
  for (const [k, e] of arm.entries) { const b = base.entries.get(k); if (!b) added.push(row(e)); else if (!same(b.selection, e.selection)) changed.push({ ...row(e), base_selection: b.selection }); }
  for (const [k, b] of base.entries) if (!arm.entries.has(k)) removed.push(row(b));
  return { snapshot_keys: base.entries.size, end_keys: arm.entries.size, added, removed, changed,
    snapshot_selections_retained: removed.length === 0 && changed.length === 0 && arm.unverifiable.length === 0,
    unverifiable: arm.unverifiable, integrity: arm.integrity, compiled_kernel_entries: arm.compiled_kernel_entries };
}

export function pairAudit(base, a, b) {
  const addedBy = env => new Map([...env.entries].filter(([k]) => !base.entries.has(k)));
  const A = addedBy(a), B = addedBy(b), common = [], conflicts = [], onlyA = [], onlyB = [];
  for (const [k, e] of A) {
    const f = B.get(k);
    if (!f) { onlyA.push(row(e)); continue; }
    if (!e.selection || !f.selection) conflicts.push({ operation: e.operation, key: e.key, selections: [e.selection, f.selection], reason: 'unverifiable' });
    else if (!same(e.selection, f.selection)) conflicts.push({ operation: e.operation, key: e.key, selections: [e.selection, f.selection], reason: 'different selection' });
    else common.push(row(e));
  }
  for (const [k, f] of B) if (!A.has(k)) onlyB.push(row(f));
  return { common_added_same_selection: common, conflicts, only_first: onlyA, only_second: onlyB };
}

if (import.meta.main) {
  const args = Bun.argv.slice(2), all = n => args.flatMap((a, i) => a === n ? [args[i + 1]] : []);
  const master = all('--master')[0], baseDir = all('--base')[0];
  if (!master || !baseDir) throw new Error('usage: autotune-audit.mjs --master DIR --base ENV_DIR --arm NAME=ENV_DIR ... [--compare A,B ...]');
  const base = readEnvironment(baseDir, master);
  const arms = Object.fromEntries(all('--arm').map(s => { const [name, dir] = s.split('='); return [name, readEnvironment(dir, master)]; }));
  const result = { base: { dir: baseDir, files: base.files, integrity: base.integrity, autotune_entries: base.autotune_entries, unverifiable: base.unverifiable },
    arms: Object.fromEntries(Object.entries(arms).map(([n, a]) => [n, { dir: a.dir, files: a.files, ...armAudit(base, a) }])),
    pairs: Object.fromEntries(all('--compare').map(p => { const [x, y] = p.split(','); return [p, pairAudit(base, arms[x], arms[y])]; })) };
  console.log(JSON.stringify(result, null, 1));
}
