"""Choose an opening count or finish relative to the value of an immediate readout.

Extra decoder adaptation to S1/S2. The action changes the next canvas and
level. The denoiser and circuit still decide the contents and their scores.
"""

import math

import torch
from torch import nn

from dre.head.trajectory import MemoryReadout


class ActionValues(nn.Module):
    """Signed advantages for continuing with each count, relative to finish."""

    def __init__(self, width):
        super().__init__()
        self.readout = MemoryReadout(width)
        with torch.random.fork_rng(devices=[]):
            self.count_basis = nn.Sequential(nn.Linear(2, width), nn.GELU(),
                                             nn.Linear(width, width), nn.GELU())
            self.posterior_lift = nn.Linear(width, width)
            self.count_coefficients = nn.Linear(width, width)
            self.local_coefficients = nn.Linear(width, 3)
        self.count_scale = math.sqrt(width)
        for layer in (self.posterior_lift, self.count_coefficients, self.local_coefficients):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, memory, scalars, law):
        law = law.detach().double()
        counts = torch.arange(law.shape[-1], dtype=memory.dtype, device=memory.device)
        basis = self.count_basis(torch.stack((counts.log1p(), (counts == 0).to(counts.dtype)), dim=-1))
        hidden = self.readout.hidden(memory, scalars, self.posterior_lift(law.to(basis.dtype) @ basis))
        advantage = -self.readout.output(hidden).double()
        cumulative = law.cumsum(-1)
        local = torch.stack((law, cumulative, 1 - cumulative), dim=-1).to(hidden.dtype)
        residual = self.count_coefficients(hidden) @ basis.T / self.count_scale
        residual = residual + torch.einsum("bi,bni->bn", self.local_coefficients(hidden), local)
        # Form the relative mass first so the mode inherits the exact old advantage.
        return advantage + (law - law.amax(-1, keepdim=True)) + residual.double()


@torch.no_grad()
def choose_opening_actions(scores, law, existing, max_slots, at_call_cap):
    """Return opening counts and whether to finish naturally, one pair per row."""
    mode = law.argmax(dim=-1)
    compulsory_birth = (existing == 0) & (mode > 0)
    choices = torch.arange(scores.shape[-1], device=scores.device)
    legal = (choices <= (max_slots - existing)[:, None]) & ((choices > 0) | ~compulsory_birth[:, None])
    best_value, best_count = scores.masked_fill(~legal, -torch.inf).max(dim=-1)
    mode_value = scores.gather(1, mode[:, None]).squeeze(1)
    prefer_mode = at_call_cap | (mode_value == best_value)
    count = torch.where(prefer_mode, mode, best_count)
    value = torch.where(at_call_cap, mode_value, best_value)
    finish = ~compulsory_birth & (value <= 0)
    # Finish and ceiling calls retain the ordinary count for counterfactual clock training.
    return torch.where(finish, mode, count), finish
