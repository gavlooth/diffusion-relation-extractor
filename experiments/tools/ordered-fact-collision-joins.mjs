export function terminalSlotMatchesBlock(block, opening, slot) {
  return block.openings.includes(opening)
    && block.readout.call === opening.call
    && slot.trajectory === opening.trajectory;
}
