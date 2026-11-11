import { describe, expect, test } from 'bun:test';
import { selectHarnessBinary } from './prepare-soft-diffusion-synthetic-run.mjs';

const artifact = (executable, { name = 'dre_relations', kind = ['lib'], test = true } = {}) =>
  JSON.stringify({ reason: 'compiler-artifact', executable, target: { name, kind, crate_types: ['lib'] }, profile: { test } });

describe('selectHarnessBinary', () => {
  test('selects the dre-relations lib test executable from cargo JSON', () => {
    const json = [
      artifact('/target/release/deps/dre_text-abc', { name: 'dre_text' }),
      artifact('/target/release/deps/dre_relations-normal', { test: false }),
      artifact('/target/release/deps/dre_relations-123'),
      '{"reason":"compiler-artifact","executable":null}',
      'not json',
    ].join('\n');
    expect(selectHarnessBinary(json)).toBe('/target/release/deps/dre_relations-123');
  });
  test('throws when no test executable matches', () => {
    expect(() => selectHarnessBinary(artifact('/target/release/deps/other-1', { name: 'other' }))).toThrow('no compiled dre-relations test executable');
  });
  test('rejects non-test library and non-library executable artifacts', () => {
    expect(() => selectHarnessBinary(artifact('/target/release/deps/dre_relations-normal', { test: false }))).toThrow('no compiled dre-relations test executable');
    expect(() => selectHarnessBinary(artifact('/target/release/dre_relations', { kind: ['bin'] }))).toThrow('no compiled dre-relations test executable');
  });
});
