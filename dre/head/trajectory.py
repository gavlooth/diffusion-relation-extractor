"""Document-memory readouts with separately widened scalar observations."""

import math

import torch
from torch import nn
from torch.nn import functional as F


DECISION_SCALARS = ('level', 'log_call', 'room_share', 'slot_share', 'hidden_share', 'held_share',
                    'zero_missing', 'missing_share', 'missing_variance',
                    'log_previous_births', 'log_previous_keeps', 'log_previous_revisions')


def decision_scalars(*, values, supplied, counts, levels, calls, probabilities, previous,
                     max_slots, no_relation):
    """Current eligible fields/count law and raw previous-call observations, per row."""
    result = []
    for row, count in enumerate(counts):
        hidden, held = 0, 0
        for slot, fixed in zip(values[row][:count], supplied[row][:count], strict=True):
            for field, (value, given) in enumerate(zip(slot, fixed, strict=True)):
                if given or field and slot[0] == no_relation:
                    continue
                hidden += value < 0
                held += value >= 0
        law = probabilities[row][:max_slots - count + 1]
        total = sum(law)
        law = [value / total for value in law]
        mean = sum(index * mass for index, mass in enumerate(law))
        variance = sum((index - mean) ** 2 * mass for index, mass in enumerate(law))
        result.append([levels[row], math.log1p(calls[row]), (max_slots-count)/max_slots, count/max_slots,
                       hidden/(5*max_slots), held/(5*max_slots), law[0], mean/max_slots,
                       variance/(max_slots*max_slots), *[math.log1p(value) for value in previous[row]]])
    return result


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

    def forward(self, memory, scalars):
        current = self.norm(memory)
        for index, lift in enumerate(self.scalar_lifts):
            current = current + F.gelu(lift(scalars[:, index:index+1]))
        return self.output(F.gelu(self.second(F.gelu(self.first(current))))).squeeze(-1)
