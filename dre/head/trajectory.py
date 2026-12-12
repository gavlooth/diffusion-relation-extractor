"""Document-memory readouts with separately widened scalar observations."""

import math

import torch
from torch import nn
from torch.nn import functional as F


DECISION_SCALARS = ('level', 'log_call', 'room_share', 'slot_share', 'hidden_share', 'held_share',
                    'zero_missing', 'missing_share', 'missing_variance',
                    'log_previous_births', 'log_previous_keeps', 'log_previous_revisions')


def decision_scalars(state, valid, counts, levels, calls, log_probabilities, previous, max_slots, no_relation):
    """Current eligible fields, legal count law and previous-call observations."""
    device = log_probabilities.device
    count = torch.tensor(counts, device=device)
    remaining = max_slots - count
    choices = torch.arange(log_probabilities.shape[1], device=device)
    law = log_probabilities.detach().double().masked_fill(choices > remaining[:, None], -torch.inf).softmax(-1)
    mean = (law * choices).sum(-1)
    variance = (law * (choices - mean[:, None]).square()).sum(-1)
    free = ~state.supplied & valid.unsqueeze(-1)
    holds = state.values >= 0
    fields = torch.arange(state.values.shape[-1], device=device)
    free = free & ((fields == 0) | (state.values[..., :1] != no_relation))
    hidden = (free & ~holds).sum((1, 2)).double() / (5 * max_slots)
    held = (free & holds).sum((1, 2)).double() / (5 * max_slots)
    progress = law.new_tensor([[level, math.log1p(call)] for level, call in zip(levels, calls, strict=True)])
    history = law.new_tensor([[math.log1p(value) for value in own] for own in previous])
    details = torch.stack((remaining.double() / max_slots, count.double() / max_slots,
                           hidden, held, law[:, 0], mean / max_slots, variance / (max_slots * max_slots)), -1)
    return torch.cat((progress, details, history), -1), mean, law


class MemoryReadout(nn.Module):
    """All hidden layers read one memory-width vector, never a narrower digest.

    Each scalar gets its own width-wide embedding, summed with separately
    normalized memory. There is no normalization across unlike scalar kinds.
    """
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.scalar_lifts = nn.ModuleList(nn.Linear(1, width) for _ in DECISION_SCALARS)
        self.first = nn.Linear(width, width)
        self.second = nn.Linear(width, width)
        self.output = nn.Linear(width, 1)

    def hidden(self, memory, scalars, correction=None):
        current = self.norm(memory)
        for index, lift in enumerate(self.scalar_lifts):
            current = current + F.gelu(lift(scalars[:, index:index+1]))
        if correction is not None:
            current = current + correction
        return F.gelu(self.second(F.gelu(self.first(current))))

    def forward(self, memory, scalars, correction=None):
        return self.output(self.hidden(memory, scalars, correction)).squeeze(-1)
