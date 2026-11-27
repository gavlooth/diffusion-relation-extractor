#!/usr/bin/env bun
// H110 tests[0]: the two arms' reverse-order fixture lines compared (fixtures.sh writes both logs).
// Every fixture must print one H110_FIXTURE line in each arm, and each arm's cargo run must pass. Across arms,
// for every fixture: identical starting condition, draw, held-row score requests (supplied fields never scored)
// and candidate lists asked for δ. In the treatment every query saw the starting condition. Where the parent
// evicts nothing, the treatment's decisions (commits with values, evictions, candidates, deferrals, δ sum, kept,
// returns and the final state) equal the parent's exactly. Exit 0 only if everything holds.
// usage: bun compare-fixtures.mjs TREATMENT_LOG PARENT_LOG
import { readFileSync } from 'node:fs';

export function parse(text) {
  const fixtures = new Map();
  for (const line of text.split('\n')) {
    const at = line.indexOf('H110_FIXTURE ');
    if (at >= 0) { const record = JSON.parse(line.slice(at + 13)); if (fixtures.has(record.fixture)) throw new Error(`fixture ${record.fixture} printed twice`); fixtures.set(record.fixture, record); }
  }
  const results = [...text.matchAll(/test result: (\w+)\. (\d+) passed; (\d+) failed/g)].map(m => ({ ok: m[1] === 'ok', passed: +m[2], failed: +m[3] }));
  // With --nocapture a test's printed lines follow its "test NAME ... " prefix on the same line, so only a line
  // ending in an outcome word names that outcome; the summary line counts every test.
  const tests = [...text.matchAll(/^test (\S+) \.\.\. (ok|FAILED|ignored)$/gm)].map(m => ({ name: m[1], outcome: m[2] }));
  const failed = [...text.matchAll(/^\s{4}(\S+)$/gm)].length && /^failures:$/m.test(text);
  if (failed) results.push({ ok: false, passed: 0, failed: 1 });
  return { fixtures, results, tests };
}

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

export function compare(treatment, parent) {
  const problems = [], rows = [];
  for (const [name, arm] of [['treatment', treatment], ['parent', parent]]) {
    if (!arm.results.length || arm.results.some(r => !r.ok || r.failed)) problems.push(`${name}: cargo test did not pass (${JSON.stringify(arm.results)})`);
    for (const t of arm.tests.filter(t => t.outcome !== 'ok')) problems.push(`${name}: ${t.name} ${t.outcome}`);
  }
  const names = [...new Set([...treatment.fixtures.keys(), ...parent.fixtures.keys()])].sort();
  if (!names.length) problems.push('no fixture lines');
  for (const name of names) {
    const t = treatment.fixtures.get(name), p = parent.fixtures.get(name), row = { fixture: name, problems: [] };
    if (!t || !p) { row.problems.push(`printed only by the ${t ? 'treatment' : 'parent'}`); rows.push(row); continue; }
    if (t.arm !== 'Treatment' || p.arm !== 'Parent') row.problems.push(`arm labels ${t.arm}/${p.arm}`);
    for (const key of ['start', 'draw', 'held_scores', 'asked']) if (!same(t[key], p[key])) row.problems.push(`${key} differs`);
    if (!t.seen.every(([, start]) => start)) row.problems.push('a treatment query saw a condition other than the starting one');
    row.parent_evicted = p.decisions.evicted; row.treatment_evicted = t.decisions.evicted;
    row.parent_committed = p.decisions.committed; row.treatment_committed = t.decisions.committed;
    row.parity_required = p.decisions.evicted.length === 0;
    if (row.parity_required && !same(t.decisions, p.decisions)) row.problems.push('the parent evicts nothing but the decisions differ');
    rows.push(row);
  }
  for (const row of rows) for (const p of row.problems) problems.push(`${row.fixture}: ${p}`);
  return { pass: problems.length === 0, fixtures: rows.length, parity_fixtures: rows.filter(r => r.parity_required).length,
    tests: { treatment: treatment.tests, parent: parent.tests }, problems, rows };
}

if (import.meta.main) {
  const [treatmentLog, parentLog] = Bun.argv.slice(2);
  if (!treatmentLog || !parentLog) throw new Error('usage: compare-fixtures.mjs TREATMENT_LOG PARENT_LOG');
  const result = compare(parse(readFileSync(treatmentLog, 'utf8')), parse(readFileSync(parentLog, 'utf8')));
  console.log(JSON.stringify(result, null, 1));
  process.exit(result.pass ? 0 : 1);
}
