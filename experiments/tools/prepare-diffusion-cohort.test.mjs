import { expect, test } from 'bun:test';
import { selectCohort, DEFAULT_SEED } from './prepare-diffusion-cohort.mjs';

const rec = id => ({ source: 'redocred', language: 'en', id, split: 'validation' });
const entry = record => ({ line: JSON.stringify(record), record });
const entriesOf = ids => ids.map(id => entry(rec(id)));

const OBSERVED_IDS = [
  'Nicky Ladanowski', 'Association of Australian Artistes', 'Lehmann Bernheimer', 'Two Doors Down',
  'ROKETSAN', 'Fyllingen Fotball', 'University College London Hospitals NHS Foundation Trust', 'Surreal (song)',
];
const freshIds = count => Array.from({ length: count }, (_, i) => `Fresh ${String(i).padStart(3, '0')}`);

test('reordering the input multiset does not change either half', () => {
  const ids = [...OBSERVED_IDS, ...freshIds(60)];
  const first = entriesOf(ids);
  const second = entriesOf([...ids].reverse());
  const a = selectCohort(first, { observedIds: OBSERVED_IDS });
  const b = selectCohort(second, { observedIds: OBSERVED_IDS });
  expect(a.report).toEqual(b.report);
  expect(a.choosing).toEqual(b.choosing);
});

test('observed documents stay out of the report half and all land in choosing', () => {
  const ids = [...OBSERVED_IDS, ...freshIds(60)];
  const cohort = selectCohort(entriesOf(ids), { observedIds: OBSERVED_IDS });
  const reportIds = new Set(cohort.report.map(r => r.id));
  const choosingIds = new Set(cohort.choosing.map(r => r.id));
  for (const id of OBSERVED_IDS) {
    expect(reportIds.has(id)).toBe(false);
    expect(choosingIds.has(id)).toBe(true);
  }
  expect(cohort.report).toHaveLength(20);
  expect(cohort.choosing).toHaveLength(20);
  expect(cohort.report.every(r => !OBSERVED_IDS.includes(r.id))).toBe(true);
  expect([...reportIds].filter(id => choosingIds.has(id))).toEqual([]);
  expect(new Set([...reportIds, ...choosingIds]).size).toBe(40);
});

test('insufficient data outside the historical id list errors', () => {
  const ids = [...OBSERVED_IDS, ...freshIds(30)];
  const cohort = () => selectCohort(entriesOf(ids), { observedIds: OBSERVED_IDS });
  expect(cohort).toThrow(/insufficient unique eligible/);
});

test('observed set larger than choosing half errors', () => {
  const observed = Array.from({ length: 25 }, (_, i) => `Observed ${String(i).padStart(2, '0')}`);
  const ids = [...observed, ...freshIds(60)];
  const cohort = () => selectCohort(entriesOf(ids), { observedIds: observed });
  expect(cohort).toThrow(/exceeds choosing half/);
});

test('duplicate canonical document ids error', () => {
  const entries = entriesOf(['dup', 'dup', ...freshIds(10)]);
  expect(() => selectCohort(entries, { observedIds: OBSERVED_IDS })).toThrow(/duplicate canonical document id/);
});

test('observed id missing from input errors', () => {
  const entries = entriesOf(freshIds(60));
  expect(() => selectCohort(entries, { observedIds: ['ghost'] })).toThrow(/native ids not found/);
});

test('non-ReDocRED source rejected', () => {
  const entries = [{ line: '{}', record: { source: 'sredfm', language: 'ar', id: 'x', split: 'validation' } }, ...entriesOf(freshIds(60))];
  expect(() => selectCohort(entries, { observedIds: OBSERVED_IDS })).toThrow(/source sredfm/);
});

test('observed never lands in report across seeds', () => {
  const ids = [...OBSERVED_IDS, ...freshIds(80)];
  const entries = entriesOf(ids);
  for (const seed of [DEFAULT_SEED, 'seed-two', 'seed-three', 'seed-four', 'seed-five']) {
    const cohort = selectCohort(entries, { observedIds: OBSERVED_IDS, seed });
    for (const row of cohort.report) expect(OBSERVED_IDS.includes(row.id)).toBe(false);
  }
});
