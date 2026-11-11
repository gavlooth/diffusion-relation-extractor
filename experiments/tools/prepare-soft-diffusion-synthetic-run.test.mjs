import { describe, expect, test } from 'bun:test';
import { selectHarnessBinary } from './prepare-soft-diffusion-synthetic-run.mjs';

const artifact = (executable, targetKind = ['test']) => JSON.stringify({ reason: 'compiler-artifact', executable, target: { kind: targetKind } });

describe('selectHarnessBinary', () => {
  test('selects the dre-relations lib test executable from cargo JSON', () => {
    const json = [
      artifact('/target/release/deps/dre_text-abc'),
      artifact('/target/release/deps/dre_relations-123'),
      artifact('/target/release/deps/dre_relations-123', ['bin']),
      '{"reason":"compiler-artifact","executable":null}',
      'not json',
    ].join('\n');
    expect(selectHarnessBinary(json)).toBe('/target/release/deps/dre_relations-123');
  });
  test('throws when no test executable matches', () => {
    expect(() => selectHarnessBinary(artifact('/target/release/deps/other-1'))).toThrow('no compiled dre-relations test executable');
  });
});
