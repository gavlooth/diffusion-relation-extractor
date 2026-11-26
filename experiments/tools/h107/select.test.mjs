// Synthetic inputs only; no real record, inventory or report is read.
import { expect, test } from 'bun:test';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { SEED, SIZE, select, writeOutputs } from './select.mjs';
import { sha256 } from '../prepare-diffusion-cohort.mjs';

const DIGEST = 'f'.repeat(64);
const record = (i, text = `text ${i}`) => ({ id: `doc-${i}`, source: 'redocred', language: 'en', split: 'validation', text, entities: [], relations: [] });
// 140 records: doc-0..doc-29 are native216, doc-30..doc-69 the Step-0 cohort (doc-50..doc-69 its report half).
function world({ tokens = () => 10, prepared = () => 'prepared', text = i => `text ${i}`, files = {} } = {}) {
  const records = Array.from({ length: 140 }, (_, i) => record(i, text(i)));
  const lines = records.map(r => JSON.stringify(r));
  const inputText = lines.join('\n') + '\n';
  const inventoryText = records.map((r, i) => JSON.stringify({ source: r.source, language: r.language, split: r.split, id: r.id,
    line_sha256: sha256(lines[i]), record_sha256: sha256(`rust ${lines[i]}`), text_sha256: sha256(r.text), tokens: tokens(i), max_tokens: 100,
    prepared: prepared(i), trusted_scoring: true })).join('\n') + '\n';
  const row = (i, partition) => ({ source: 'redocred', language: 'en', id: `doc-${i}`, line_sha256: sha256(lines[i]), key: 'k', partition });
  const step0 = { records: Array.from({ length: 40 }, (_, k) => row(30 + k, k < 20 ? 'choosing' : 'report')) };
  const cohort20 = { format: 'diffusion-step0-cohort-v1', source_file: '/v.jsonl', source_sha256: sha256(inputText), records: step0.records.slice(20).map(r => ({ ...r })) };
  const root = mkdtempSync(join(tmpdir(), 'h107-audit-'));
  for (const [name, content] of Object.entries(files)) { mkdirSync(join(root, name, '..'), { recursive: true }); writeFileSync(join(root, name), typeof content === 'string' ? content : JSON.stringify(content(lines, records))); }
  return { inputText, inputSha256: sha256(inputText), nativeIds: Array.from({ length: 30 }, (_, i) => `doc-${i}`), step0, cohort20, inventoryText,
    digest: DIGEST, auditRoots: [root], lines, records, root };
}
const rosterOf = w => select(w).roster;

test('selects the first 47 in key order outside the excluded records, all preparable, and writes the run inputs', () => {
  const w = world({ files: { 'a/report.json': () => ({ model_sha256: DIGEST, modes: { documents: [{ id: 'doc-0', record_sha256: 'x' }] } }),
    'b/other.json': () => ({ unrelated: 'doc-100' }) } });
  const result = select(w);
  expect(result.problems).toEqual([]);
  expect(result.roster.length).toBe(SIZE);
  expect(result.excluded).toBe(70);
  const ids = result.roster.map(r => +r.id.split('-')[1]);
  expect(ids.every(i => i >= 70)).toBe(true);
  const keys = result.roster.map(r => r.key);
  expect(keys).toEqual([...keys].sort());
  expect(result.roster[0].key).toBe(sha256([SEED, 'redocred', 'en', result.roster[0].id].join('\0')));
  expect(result.audit.files.length).toBe(1);
  expect(result.cohortRows.length).toBe(20);
  const out = join(w.root, 'out');
  writeOutputs(out, result, { inputPath: '/v.jsonl', inputSha256: w.inputSha256, inputs: { cohort20Source: { file: '/v.jsonl', sha256: w.inputSha256 } } });
  const decision = JSON.parse(readFileSync(join(out, 'decision-set.json'), 'utf8'));
  expect(decision.records.length).toBe(SIZE);
  expect(decision.records.every(r => r.partition === 'report')).toBe(true);
  const shards = JSON.parse(readFileSync(join(out, 'shards.json'), 'utf8')).shards;
  expect(shards.length).toBe(67);
  for (const s of shards) {
    const text = readFileSync(join(out, s.file), 'utf8');
    expect(sha256(text)).toBe(s.sha256);
    expect(JSON.parse(text).records.length).toBe(1);
  }
  const deadlines = JSON.parse(readFileSync(join(out, 'deadlines.json'), 'utf8'));
  expect(Object.keys(deadlines).length).toBe(67);
  expect(Object.values(deadlines).every(ms => ms === 600000)).toBe(true);
  expect(() => writeOutputs(out, result, { inputPath: '/v.jsonl', inputSha256: w.inputSha256, inputs: {} })).toThrow('exists');
});

test('a record over the token limit is passed over, never replaced after selection', () => {
  const base = rosterOf(world());
  const skip = +base[3].id.split('-')[1];
  const result = select(world({ tokens: i => i === skip ? 101 : 10 }));
  expect(result.problems).toEqual([]);
  expect(result.passed.map(p => p.id)).toEqual([`doc-${skip}`]);
  expect(result.roster.map(r => r.id)).not.toContain(`doc-${skip}`);
  expect(result.roster.slice(0, 3).map(r => r.id)).toEqual(base.slice(0, 3).map(r => r.id));
});

test('a selected record the run cannot prepare fails the selection', () => {
  const first = +rosterOf(world())[0].id.split('-')[1];
  const result = select(world({ prepared: i => i === first ? { error: 'ontology lacks x' } : 'prepared' }));
  expect(result.problems.some(p => p.includes('cannot prepare'))).toBe(true);
  expect(() => writeOutputs('/nonexistent-h107', result, {})).toThrow('selection failed');
});

test('a roster text that is also an excluded record fails the selection', () => {
  const first = +rosterOf(world())[0].id.split('-')[1];
  const result = select(world({ text: i => i === first || i === 5 ? 'shared text' : `text ${i}` }));
  expect(result.problems.some(p => p.includes('is also excluded record doc-5'))).toBe(true);
});

test('overlap with a final-A file by id, line hash, Rust hash or text hash fails, whatever the file name', () => {
  for (const pick of [(r, l) => r.id, (r, l) => sha256(l), (r, l) => sha256(`rust ${l}`), (r, l) => sha256(r.text)]) {
    const first = +rosterOf(world())[0].id.split('-')[1];
    const w = world({ files: { 'deep/x/notes.json': (lines, records) => ({ digest: DIGEST, values: [pick(records[first], lines[first])] }) } });
    const result = select(w);
    expect(result.problems.some(p => p.includes('is in final-A file'))).toBe(true);
  }
});

test('files without the digest are not audited; unverifiable or unparsable final-A files fail', () => {
  const first = +rosterOf(world())[0].id.split('-')[1];
  const clean = select(world({ files: { 'other.json': (lines, records) => ({ documents: [{ id: records[first].id }] }) } }));
  expect(clean.problems).toEqual([]);
  const unverifiable = select(world({ files: { 'r.json': () => ({ model: DIGEST, per_document: [{ seconds: 3 }] }) } }));
  expect(unverifiable.problems.some(p => p.includes('has no id, document'))).toBe(true);
  const broken = select(world({ files: { 'r.json': `{"model":"${DIGEST}",` } }));
  expect(broken.problems.some(p => p.includes('not JSON'))).toBe(true);
  const numbers = select(world({ files: { 'r.json': () => ({ model: DIGEST, documents: [1, 2], records: ['doc-1'] }) } }));
  expect(numbers.problems).toEqual([]);
});

test('a changed validation file or a misaligned inventory is refused', () => {
  const w = world();
  expect(() => select({ ...w, inputSha256: 'a'.repeat(64) })).toThrow('differs from its pinned sha256');
  const rows = w.inventoryText.trim().split('\n');
  expect(() => select({ ...w, inventoryText: [rows[1], rows[0], ...rows.slice(2)].join('\n') })).toThrow('is not record line');
});
