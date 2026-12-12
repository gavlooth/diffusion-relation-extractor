"""A positive level decrement read from document memory.

Extra adaptation to S1/S2: a learned document-wide grid replaces the fixed grid.
The level remains the forward corruption's fact-survival level (D4/D5); the
clock never enters the denoiser except through that existing level interface.
"""

import torch
from torch import nn
from torch.nn import functional as F

from dre.head.trajectory import DecisionInputs


class ClockReadout(DecisionInputs):
    def __init__(self, width, current_width):
        super().__init__(width, current_width)
        self.first = nn.Linear(self.input_width, width)
        self.second = nn.Linear(width, width)
        self.output = nn.Linear(width, 1)

    def forward(self, memory, current, scalars, law):
        inputs = self.project(memory, current, scalars, law)
        hidden = F.gelu(self.second(F.gelu(self.first(inputs))))
        return self.output(hidden).squeeze(-1), hidden


class LevelClock(nn.Module):
    def __init__(self, width, current_width):
        super().__init__()
        self.readout = ClockReadout(width, current_width)

    def forward(self, memory, current_read, levels, scalars, law, remaining_calls):
        logits, hidden = self.readout(memory, current_read, scalars, law)
        # The operational call allowance can take the grid below FP32's range.
        ratio = torch.sigmoid(-logits.double())
        current = torch.as_tensor(levels, dtype=torch.float64, device=memory.device)
        zero = torch.zeros_like(current)
        remaining = torch.as_tensor(remaining_calls, dtype=torch.float64, device=memory.device)
        # Reserve one representable decrement for every remaining machine call,
        # plus a positive successor for terminal rows read beside active rows.
        least = torch.nextafter(zero, current) * (remaining + 1).clamp_min(1)
        next_level = (current * ratio).clamp(min=least, max=torch.nextafter(current, zero))
        return next_level, hidden
