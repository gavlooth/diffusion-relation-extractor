import { expect, test } from 'bun:test';
import { spanKey, terminalSlotMatchesBlock } from './ordered-fact-collision-joins.mjs';

test('rejects terminal slots moved to another readout block with the same call', () => {
  const opening = { call: 7, trajectory: 2, terminal: true };
  const openingBlock = { readout: { call: 7 }, openings: [opening] };
  const duplicateCallBlock = { readout: { call: 7 }, openings: [] };
  const slot = { trajectory: 2, slot: 0 };

  expect(terminalSlotMatchesBlock(openingBlock, opening, slot)).toBe(true);
  expect(terminalSlotMatchesBlock(duplicateCallBlock, opening, slot)).toBe(false);
});

test('keeps in-bounds reversed spans out of complete facts', () => {
  expect(spanKey([80, 20], 100)).toBeUndefined();
  expect(spanKey([20, 80], 100)).toEqual([20, 80]);
});

test('checks numeric endpoints for bounds before missing or malformed classification', () => {
  expect(spanKey([80, null], 100)).toBeNull();
  expect(() => spanKey([101, null], 100)).toThrow(RangeError);
  expect(() => spanKey([101, 1.5], 100)).toThrow(RangeError);
});