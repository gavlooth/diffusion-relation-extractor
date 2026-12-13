"""Document-memory readouts with separately widened scalar observations."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from dre.head.memory import scalar_lift_width


DECISION_SCALARS = ('level', 'log_call', 'room_share', 'slot_share', 'hidden_share', 'held_share',
                    'zero_missing', 'missing_share', 'missing_variance',
                    'log_previous_births', 'log_previous_keeps', 'log_previous_revisions',
                    'missing_reduction', 'hidden_reduction', 'missing_slowdown', 'hidden_slowdown')
# The operational canvas has 256 slots. Its count law includes zero.
COUNT_LAW_WIDTH = 257
# Progress, canvas and fields, count moments, and previous actions.
DECISION_GROUPS = ((2, 64), (4, 128), (3, 128), (3, 128), (4, 128))


def refinement_progress(scalars, previous, calls):
    """Positive slowdown means the last call resolved less than its predecessor."""
    observations = scalars[:, [7, 4]]  # expected missing share and hidden field share
    age = torch.as_tensor(calls, device=scalars.device)[:, None]
    reduction = torch.where(age > 0, previous[:, :2] - observations, 0)
    slowdown = torch.where(age > 1, previous[:, 2:] - reduction, 0)
    return torch.cat((scalars, reduction, slowdown), -1)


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


def unit_scale(block):
    """One RMS normalisation per input block, so no block's units set the scale of another."""
    return F.rms_norm(block, (block.shape[-1],))


class DecisionInputs(nn.Module):
    """Keep distinct observations available to a clock or stopping readout.

    Every vector block (document memory, current read, count law, the law's lift and each scalar
    group's lift) reaches the readout at unit RMS. The raw decision scalars are bounded shares,
    levels and `log1p` counts and stay as they are.
    """

    def __init__(self, width, current_width):
        super().__init__()
        self.scalar_groups = nn.ModuleList(nn.Linear(size, scalar_lift_width(base, width, size))
                                           for size, base in DECISION_GROUPS)
        self.law_lift = nn.Linear(COUNT_LAW_WIDTH, scalar_lift_width(256, width, 1))
        self.input_width = (width + current_width + len(DECISION_SCALARS) + COUNT_LAW_WIDTH
                            + sum(layer.out_features for layer in self.scalar_groups) + self.law_lift.out_features)

    def project(self, memory, current, scalars, law):
        if law.shape[-1] > COUNT_LAW_WIDTH:
            raise ValueError(f"the count law supports at most {COUNT_LAW_WIDTH - 1} slots")
        scalars = scalars.to(memory)
        law = F.pad(law.detach().to(memory), (0, COUNT_LAW_WIDTH - law.shape[-1]))
        kinds = scalars.split([size for size, _ in DECISION_GROUPS], -1)
        lifted = (unit_scale(F.gelu(layer(kind))) for layer, kind in zip(self.scalar_groups, kinds, strict=True))
        law = unit_scale(law)
        return torch.cat((unit_scale(memory), unit_scale(current), scalars, *lifted, law,
                          unit_scale(F.gelu(self.law_lift(law)))), -1)
