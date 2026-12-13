"""Choose the count mode and read the value of continuing with it.

The count and stop decisions set the next canvas and whether to run another
call. The circuit still determines fact contents and scores.
"""

import math

import torch
from torch import nn

from dre.head.trajectory import DecisionInputs, decision_lift_width, scalar_lift, unit_scale


class FinishReadout(DecisionInputs):
    """The stop GRU. Its slot query reads its previous state and the clock's read of this call:
    on the first call with slots the previous state has seen only the empty canvas."""

    def __init__(self, width, current_width, keep_width, slot_feature_width):
        super().__init__(width, current_width)
        self.next_level_lift = scalar_lift(1, decision_lift_width(1, width))
        self.slot_query = nn.Linear(2 * width, keep_width)
        level_width = 1 + self.next_level_lift[2].out_features
        self.recurrent = nn.GRUCell(self.input_width + width + level_width + keep_width + slot_feature_width, width)
        self.output = nn.Linear(width, 1)

    def forward(self, memory, current, scalars, law, clock_hidden, next_level,
                keep_slots, slot_features, valid, previous):
        inputs = self.project(memory.detach(), current.detach(), scalars.detach(), law)
        level = next_level.detach().to(inputs).unsqueeze(-1)
        clock = unit_scale(clock_hidden.detach().to(inputs))
        if previous is None:
            previous = torch.zeros_like(memory)
        query = self.slot_query(torch.cat((previous, clock), -1))
        keep_slots = keep_slots.detach().to(query).masked_fill(~valid.unsqueeze(-1), 0)
        slot_features = slot_features.detach().to(query).masked_fill(~valid.unsqueeze(-1), 0)
        scores = (keep_slots @ query.unsqueeze(-1)).transpose(1, 2) / math.sqrt(query.shape[-1])
        scores = scores.masked_fill(~valid.unsqueeze(1), -torch.inf)
        scores = scores.masked_fill(~valid.any(-1).reshape(-1, 1, 1), 0)
        weights = scores.softmax(-1).masked_fill(~valid.unsqueeze(1), 0)
        pooled_slots = (weights @ keep_slots).squeeze(1)
        pooled_features = (weights @ slot_features).squeeze(1)
        inputs = torch.cat((inputs, clock, level, unit_scale(self.next_level_lift(level)),
                            unit_scale(pooled_slots), pooled_features), -1)
        state = self.recurrent(inputs, previous)
        return -self.output(state).squeeze(-1).double(), state


class ActionValues(nn.Module):
    """Signed advantage of continuing with the count mode over finishing."""

    def __init__(self, width, current_width, keep_width, slot_feature_width=35):
        super().__init__()
        self.readout = FinishReadout(width, current_width, keep_width, slot_feature_width)

    def forward(self, memory, current, scalars, law, clock_hidden, next_level,
                keep_slots, slot_features, valid, previous):
        return self.readout(memory, current, scalars, law, clock_hidden, next_level,
                            keep_slots, slot_features, valid, previous)


@torch.no_grad()
def choose_opening_actions(advantage, law, existing, max_slots):
    """Open the legal count mode and let empty canvases follow inventory."""
    counts = torch.arange(law.shape[-1], device=law.device)
    mode = law.masked_fill(counts > (max_slots - existing)[:, None], -torch.inf).argmax(-1)
    finish = torch.where(existing == 0, mode == 0, advantage <= 0)
    return mode, finish
