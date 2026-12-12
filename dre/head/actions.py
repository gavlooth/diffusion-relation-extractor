"""Choose the count mode and read the value of continuing with it.

The count and stop decisions set the next canvas and whether to run another
call. The circuit still determines fact contents and scores.
"""

import torch
from torch import nn
from torch.nn import functional as F

from dre.head.trajectory import MemoryInputs


class FinishReadout(MemoryInputs):
    def __init__(self, width):
        super().__init__(width)
        self.next_level_lift = nn.Linear(1, width)
        self.recurrent = nn.GRUCell(width, width)
        self.output = nn.Linear(width, 1)

    def forward(self, memory, scalars, next_level, previous):
        current = self.project(memory.detach(), scalars.detach())
        current = current + F.gelu(self.next_level_lift(next_level.detach().to(current).unsqueeze(-1)))
        state = self.recurrent(current, previous)
        return -self.output(state).squeeze(-1).double(), state


class ActionValues(nn.Module):
    """Signed advantage of continuing with the count mode over finishing."""

    def __init__(self, width):
        super().__init__()
        self.readout = FinishReadout(width)

    def forward(self, memory, scalars, next_level, previous):
        return self.readout(memory, scalars, next_level, previous)


@torch.no_grad()
def choose_opening_actions(advantage, law, existing, max_slots):
    """Open the legal count mode and let empty canvases follow inventory."""
    counts = torch.arange(law.shape[-1], device=law.device)
    mode = law.masked_fill(counts > (max_slots - existing)[:, None], -torch.inf).argmax(-1)
    finish = torch.where(existing == 0, mode == 0, advantage <= 0)
    return mode, finish
