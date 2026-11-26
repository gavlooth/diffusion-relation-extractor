#!/usr/bin/env bun
// H107 decision set (change.decision_set, decision_set_selection), fixed before any model run, with the audit
// of recorded final-A evaluation rosters and the run inputs derived from it. No model output is read.
//
// Selection: prepare-diffusion-cohort.mjs's stable hash (sha256 of seed, source, language, id; seed
//   'H107-decision-set-v1') over the pinned validation file; the excluded list is the historical native216 id list
//   plus every record of the frozen 40-record Step-0 cohort, all placed in the choosing half (whose size is their
//   count, so it carries no new record); the report half in key order; the first 47 whose token count (eval_modes
//   --record-inventory: the bundle tokenizer, as the run counts) fits encoder.max_tokens. A selected record the
//   run could not prepare fails the selection; nothing is replaced.
// Coverage, recorded per roster record: line, Rust record and text sha256; token count; trusted-scoring coverage
//   (the inventory row); text aliases (other validation lines with the same text). A text alias that is excluded
//   (native216 or Step-0) fails the selection.
// Audit: every *.json under each --audit-root (symbolic links not followed, each file once) whose bytes contain the
//   final-A model digest is a final-A file. Each must parse. In it, every element of an array under a key
//   documents, per_document or records is a document entry: an object entry needs a string id, document,
//   record_sha256 or line_sha256 (else its identity is unverifiable); string entries are identities; numbers are
//   per-document values, not entries. Overlap: a roster record's id, line sha256, Rust record sha256 or text sha256
//   equal to any string anywhere in a final-A file. Overlap or an unverifiable identity fails the selection.
// Outputs in OUT (fresh): roster.json (everything above), decision-set.json (the run manifest of the 47 alone,
//   eval_modes' frozen-cohort format), shards/decision-NN.json and shards/cohort-NN.json (one record each, in
//   roster order and in report-cohort order), shards.json (the ordered shards with their sha256), deadlines.json
//   (Rust record sha256 -> 600000 ms for the 47 and the 20: H105/H106's frozen per-document deadline).
// Usage: bun experiments/tools/h107/select.mjs --input VALIDATION.jsonl --input-sha256 HEX --native-ids JSON
//   --step0 COHORT40.json --cohort20 REPORT_COHORT.json --inventory INVENTORY.jsonl --digest HEX
//   --audit-root DIR [--audit-root DIR ...] --out OUT
import { existsSync, lstatSync, mkdirSync, readdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { isObserved, normalizeObserved, selectCohort, sha256 } from '../prepare-diffusion-cohort.mjs';

export const SEED = 'H107-decision-set-v1', SIZE = 47, DEADLINE_MS = 600000, FORMAT = 'diffusion-step0-cohort-v1';
const DOCUMENT_KEYS = new Set(['documents', 'per_document', 'records']);
const IDENTITY_KEYS = ['id', 'document', 'record_sha256', 'line_sha256'];

// Every string in a JSON value, and its document entries (see the header).
function scan(value, strings, entries, problems, where, key = null) {
  if (typeof value === 'string') { strings.add(value); return; }
  if (Array.isArray(value)) {
    for (const item of value) {
      if (DOCUMENT_KEYS.has(key)) {
        if (item && typeof item === 'object' && !Array.isArray(item)) {
          if (!IDENTITY_KEYS.some(k => typeof item[k] === 'string')) problems.push(`${where}: a ${key} entry has no id, document, record_sha256 or line_sha256`);
          else entries.count++;
        } else if (typeof item === 'string') entries.count++;
        else if (typeof item !== 'number') problems.push(`${where}: a ${key} entry is neither an object, a string nor a number`);
      }
      scan(item, strings, entries, problems, where, null);
    }
    return;
  }
  if (value && typeof value === 'object') for (const [k, v] of Object.entries(value)) scan(v, strings, entries, problems, where, k);
}

function* jsonFiles(root, seen) {
  const stack = [root];
  while (stack.length) {
    const dir = stack.pop();
    let names;
    try { names = readdirSync(dir); } catch (error) { throw new Error(`audit: cannot list ${dir}: ${error.message}`); }
    for (const name of names.sort()) {
      const path = join(dir, name), stat = lstatSync(path);
      if (stat.isSymbolicLink()) continue;
      if (stat.isDirectory()) { stack.push(path); continue; }
      if (!stat.isFile() || !name.endsWith('.json')) continue;
      const real = realpathSync(path);
      if (seen.has(real)) continue;
      seen.add(real);
      yield real;
    }
  }
}

// The final-A files under the roots: path, sha256, bytes, document entries, and every string they hold.
export function audit(roots, digest) {
  const seen = new Set(), files = [], problems = [];
  let scanned = 0;
  for (const root of roots) for (const path of jsonFiles(root, seen)) {
    scanned++;
    const bytes = readFileSync(path);
    if (!bytes.includes(digest)) continue;
    const text = bytes.toString('utf8'), strings = new Set(), entries = { count: 0 };
    let value;
    try { value = JSON.parse(text); } catch (error) { problems.push(`${path}: not JSON (${error.message})`); continue; }
    scan(value, strings, entries, problems, path);
    files.push({ path, sha256: sha256(bytes), bytes: bytes.length, document_entries: entries.count, strings });
  }
  return { scanned, files, problems };
}

export function select({ inputText, inputSha256, nativeIds, step0, cohort20, inventoryText, digest, auditRoots }) {
  const problems = [];
  if (sha256(inputText) !== inputSha256) throw new Error('validation file differs from its pinned sha256');
  const entries = inputText.split('\n').filter(line => line.trim()).map(line => ({ line, record: JSON.parse(line) }));
  const inventory = inventoryText.split('\n').filter(line => line.trim()).map(line => JSON.parse(line));
  if (inventory.length !== entries.length) throw new Error(`inventory has ${inventory.length} rows for ${entries.length} records`);
  const byLine = new Map();
  inventory.forEach((row, i) => {
    if (row.line_sha256 !== sha256(entries[i].line) || row.id !== entries[i].record.id) throw new Error(`inventory row ${i} is not record line ${i}`);
    byLine.set(row.line_sha256, row);
  });
  const maxTokens = inventory[0].max_tokens;
  if (!Number.isInteger(maxTokens) || inventory.some(row => row.max_tokens !== maxTokens || !Number.isInteger(row.tokens))) throw new Error('inventory token counts or limit malformed');
  const step0Ids = step0.records.map(({ source, language, id }) => ({ source, language, id }));
  if (step0Ids.length !== 40) throw new Error(`the Step-0 cohort holds ${step0Ids.length} records, not 40`);
  const observedIds = [...nativeIds, ...step0Ids], observed = normalizeObserved(observedIds);
  const excluded = entries.filter(({ record }) => isObserved(record, observed)).length;
  const cohort = selectCohort(entries, { observedIds, reportSize: entries.length - excluded, chooseSize: excluded, seed: SEED });
  const roster = [], passed = [];
  for (const [rank, row] of cohort.report.entries()) {
    if (roster.length === SIZE) break;
    const facts = byLine.get(row.line_sha256);
    if (facts.tokens > maxTokens) { passed.push({ rank, id: row.id, tokens: facts.tokens }); continue; }
    roster.push({ rank, ...row, record_sha256: facts.record_sha256, text_sha256: facts.text_sha256, tokens: facts.tokens,
      prepared: facts.prepared, trusted_scoring: facts.trusted_scoring });
  }
  if (roster.length !== SIZE) problems.push(`only ${roster.length} records fit ${maxTokens} tokens`);
  for (const r of roster) if (r.prepared !== 'prepared') problems.push(`${r.id}: the run cannot prepare it (${JSON.stringify(r.prepared)})`);
  if (new Set(roster.map(r => r.record_sha256)).size !== roster.length) problems.push('two roster records share a Rust record hash');
  const byText = new Map();
  for (const { line, record } of entries) {
    const text = byLine.get(sha256(line)).text_sha256;
    byText.set(text, [...(byText.get(text) ?? []), record]);
  }
  for (const r of roster) {
    const aliases = byText.get(r.text_sha256).filter(record => record.id !== r.id);
    r.text_aliases = aliases.map(a => ({ source: a.source, language: a.language, id: a.id, excluded: isObserved(a, observed) }));
    for (const a of r.text_aliases) if (a.excluded) problems.push(`${r.id}: its text is also excluded record ${a.id}`);
  }
  const cohortRows = cohort20.records.map(row => {
    const facts = byLine.get(row.line_sha256);
    if (!facts || facts.id !== row.id) { problems.push(`report-cohort record ${row.id} is not a validation line`); return null; }
    return { ...row, record_sha256: facts.record_sha256, text_sha256: facts.text_sha256, tokens: facts.tokens, prepared: facts.prepared, trusted_scoring: facts.trusted_scoring };
  });
  if (cohortRows.length !== 20) problems.push(`the report cohort holds ${cohortRows.length} records, not 20`);
  const { scanned, files, problems: auditProblems } = audit(auditRoots, digest);
  problems.push(...auditProblems);
  const overlaps = [];
  for (const r of roster) for (const f of files) for (const [kind, value] of [['id', r.id], ['line_sha256', r.line_sha256], ['record_sha256', r.record_sha256], ['text_sha256', r.text_sha256]]) {
    if (f.strings.has(value)) overlaps.push({ id: r.id, kind, file: f.path });
  }
  for (const o of overlaps) problems.push(`${o.id}: its ${o.kind} is in final-A file ${o.file}`);
  return { problems, maxTokens, excluded, others: entries.length - excluded, roster, passed, cohortRows,
    audit: { roots: auditRoots, digest, scanned_json_files: scanned, problems: auditProblems,
      files: files.map(({ strings, ...f }) => ({ ...f, strings: strings.size })), overlaps } };
}

const manifest = (source, records) => ({ format: FORMAT, seed: SEED, source_file: source.file, source_sha256: source.sha256,
  records: records.map(({ source: s, language, id, line_sha256, key }) => ({ source: s, language, id, line_sha256, key, partition: 'report' })) });

// Writes the outputs (see the header) for a selection without problems.
export function writeOutputs(out, result, { inputPath, inputSha256, inputs }) {
  if (result.problems.length) throw new Error(`selection failed; nothing written:\n${result.problems.join('\n')}`);
  if (existsSync(out)) throw new Error(`${out} exists; use a fresh OUT`);
  mkdirSync(join(out, 'shards'), { recursive: true });
  const source = { file: inputPath, sha256: inputSha256 };
  const write = (name, value) => { const text = JSON.stringify(value, null, 1) + '\n'; writeFileSync(join(out, name), text); return sha256(text); };
  const shards = [];
  result.roster.forEach((r, i) => {
    const file = `shards/decision-${String(i + 1).padStart(2, '0')}.json`;
    shards.push({ set: 'decision', index: i + 1, file, sha256: write(file, manifest(source, [r])), id: r.id, record_sha256: r.record_sha256 });
  });
  result.cohortRows.forEach((r, i) => {
    const file = `shards/cohort-${String(i + 1).padStart(2, '0')}.json`;
    shards.push({ set: 'cohort', index: i + 1, file, sha256: write(file, manifest(inputs.cohort20Source, [r])), id: r.id, record_sha256: r.record_sha256 });
  });
  const decisionSet = write('decision-set.json', manifest(source, result.roster));
  const deadlines = write('deadlines.json', Object.fromEntries([...result.roster, ...result.cohortRows].map(r => [r.record_sha256, DEADLINE_MS])));
  write('shards.json', { shards });
  write('roster.json', { format: 'h107-decision-set-v1', seed: SEED, size: SIZE, source, inputs,
    max_tokens: result.maxTokens, excluded_records: result.excluded, eligible_records: result.others,
    passed_for_tokens: result.passed, records: result.roster, cohort20: result.cohortRows, audit: result.audit,
    outputs: { decision_set_sha256: decisionSet, deadlines_sha256: deadlines, deadline_ms: DEADLINE_MS, shards: shards.length },
    statement: 'Disjoint from the audited final-A files only; no wider unseen status is asserted.' });
}

if (import.meta.main) {
  const args = Bun.argv.slice(2), all = name => args.flatMap((a, i) => a === name ? [args[i + 1]] : []);
  const one = name => { const v = all(name); if (v.length !== 1 || !v[0]) throw new Error(`select.mjs needs exactly one ${name}`); return v[0]; };
  const file = path => readFileSync(path, 'utf8');
  const inputPath = one('--input'), inputSha256 = one('--input-sha256');
  const paths = { native_ids: one('--native-ids'), step0: one('--step0'), cohort20: one('--cohort20'), inventory: one('--inventory') };
  const inputs = Object.fromEntries(Object.entries(paths).map(([k, p]) => [k, { path: p, sha256: sha256(readFileSync(p)) }]));
  const cohort20 = JSON.parse(file(paths.cohort20));
  inputs.cohort20Source = { file: cohort20.source_file, sha256: cohort20.source_sha256 };
  const result = select({ inputText: file(inputPath), inputSha256, nativeIds: JSON.parse(file(paths.native_ids)), step0: JSON.parse(file(paths.step0)),
    cohort20, inventoryText: file(paths.inventory), digest: one('--digest'), auditRoots: all('--audit-root') });
  writeOutputs(one('--out'), result, { inputPath, inputSha256, inputs });
  console.log(JSON.stringify({ roster: result.roster.map(r => r.id), audit: { scanned: result.audit.scanned_json_files, final_a_files: result.audit.files.length } }));
}
