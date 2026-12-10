"""A positive level decrement read from document memory.

Extra adaptation to S1/S2: a learned document-wide grid replaces the fixed grid.
The level remains the forward corruption's fact-survival level (D4/D5); the
clock never enters the denoiser except through that existing level interface.
"""

import torch
from torch import nn
from dre.head.trajectory import MemoryReadout


class LevelClock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.readout = MemoryReadout(width)

    def ratio(self, memory, scalars):
        """Remaining fraction; its complement is the positive decrement fraction."""
        logits = self.readout(memory, scalars)
        # The operational call allowance can take the grid below FP32's range.
        return torch.sigmoid(-logits.double())

    def forward(self, memory, levels, scalars):
        current = torch.as_tensor(levels, dtype=torch.float64, device=memory.device)
        zero = torch.zeros_like(current)
        return (current * self.ratio(memory, scalars)).clamp(min=torch.nextafter(zero, current),
                                                            max=torch.nextafter(current, zero))
