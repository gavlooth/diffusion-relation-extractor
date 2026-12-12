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
        with torch.random.fork_rng(devices=[]):
            self.opening_lift = nn.Linear(1, width)
        nn.init.zeros_(self.opening_lift.weight)
        nn.init.zeros_(self.opening_lift.bias)

    def ratio(self, memory, scalars, openings):
        """Remaining fraction; its complement is the positive decrement fraction."""
        counts = torch.as_tensor(openings, device=memory.device, dtype=memory.dtype)
        logits = self.readout(memory, scalars, self.opening_lift(counts.log1p().unsqueeze(-1)))
        # The operational call allowance can take the grid below FP32's range.
        return torch.sigmoid(-logits.double())

    def forward(self, memory, levels, scalars, remaining_calls, openings):
        current = torch.as_tensor(levels, dtype=torch.float64, device=memory.device)
        zero = torch.zeros_like(current)
        remaining = torch.as_tensor(remaining_calls, dtype=torch.float64, device=memory.device)
        # Reserve one representable decrement for every remaining machine call,
        # plus a positive successor for terminal rows read beside active rows.
        least = torch.nextafter(zero, current) * (remaining + 1).clamp_min(1)
        return (current * self.ratio(memory, scalars, openings)).clamp(min=least, max=torch.nextafter(current, zero))
