export function terminalSlotMatchesBlock(block, opening, slot) {
  return block.openings.includes(opening)
    && block.readout.call === opening.call
    && slot.trajectory === opening.trajectory;
}
export function spanKey(value, textBytes) {
  if (value === null) return null;
  if (Array.isArray(value)) {
    for (const endpoint of value) {
      if (typeof endpoint === 'number' && (endpoint < 0 || endpoint > textBytes)) {
        throw new RangeError('Span endpoint lies outside source text');
      }
    }
  }
  if (!Array.isArray(value) || value.length !== 2) return undefined;
  if (value.some((endpoint) => endpoint !== null && !Number.isSafeInteger(endpoint))) return undefined;
  if (value.some((endpoint) => endpoint === null)) return null;
  if (value[0] >= value[1]) return undefined;
  return value;
}
