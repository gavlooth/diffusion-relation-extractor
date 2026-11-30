import { expect, test } from 'bun:test';
import { terminalSlotMatchesBlock } from './ordered-fact-collision-joins.mjs';

test('rejects terminal slots moved to another readout block with the same call', () => {
  const opening = { call: 7, trajectory: 2, terminal: true };
  const openingBlock = { readout: { call: 7 }, openings: [opening] };
  const duplicateCallBlock = { readout: { call: 7 }, openings: [] };
  const slot = { trajectory: 2, slot: 0 };

  expect(terminalSlotMatchesBlock(openingBlock, opening, slot)).toBe(true);
  expect(terminalSlotMatchesBlock(duplicateCallBlock, opening, slot)).toBe(false);
});
