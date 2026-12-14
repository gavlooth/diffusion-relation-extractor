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
# Sizes of the scalar groups: progress, canvas and fields, count moments, previous actions, and the
# reductions of missing and hidden shares with their slowdowns.
DECISION_GROUP_SIZES = (2, 4, 3, 3, 4)


def decision_lift_width(size, memory_width):
    """Channels a group of `size` scalars is lifted to beside its raw values: 32 for one or two
    values and 48 for more (owner, 2026-12-13, sized by cost), at memory width 512 and scaled with
    it like the other decision lifts."""
    return scalar_lift_width(32 if size <= 2 else 48, memory_width, size)


def scalar_lift(size, width):
    """Two GELU layers widening one scalar group, as the keep and revision networks do."""
    return nn.Sequential(nn.Linear(size, width), nn.GELU(), nn.Linear(width, width), nn.GELU())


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
    return F.rms_norm(block, (block.shape[-1],), eps=1e-5)


class DecisionInputs(nn.Module):
    """Keep distinct observations available to the diffusion clock.

    The readout reads the document memory at unit RMS and, of the document memory's current read,
    only the part that starts it (`DocumentMemory.raw_read_width`): its two normalised pools and
    raw scalars, without the memory's own lifts of those scalars. The decision scalars stay raw
    beside a two-layer lift per group; each lift, the count law and the law's lift reach the
    readout at unit RMS.
    """

    def __init__(self, width, current_width):
        super().__init__()
        self.current_width = current_width
        self.scalar_groups = nn.ModuleList(scalar_lift(size, decision_lift_width(size, width))
                                           for size in DECISION_GROUP_SIZES)
        self.law_lift = nn.Linear(COUNT_LAW_WIDTH, scalar_lift_width(256, width, 1))
        lifted = sum(group[2].out_features for group in self.scalar_groups)
        self.input_width = (width + current_width + len(DECISION_SCALARS) + COUNT_LAW_WIDTH
                            + lifted + self.law_lift.out_features)

    def project(self, memory, current, scalars, law):
        if law.shape[-1] > COUNT_LAW_WIDTH:
            raise ValueError(f"the count law supports at most {COUNT_LAW_WIDTH - 1} slots")
        current = current[..., :self.current_width]
        scalars = scalars.to(memory)
        law = F.pad(law.detach().to(memory), (0, COUNT_LAW_WIDTH - law.shape[-1]))
        kinds = scalars.split(DECISION_GROUP_SIZES, -1)
        lifted = (unit_scale(group(kind)) for group, kind in zip(self.scalar_groups, kinds, strict=True))
        law = unit_scale(law)
        return torch.cat((unit_scale(memory), current, scalars, *lifted, law,
                          unit_scale(F.gelu(self.law_lift(law)))), -1)
