"""Labels and recurrent replay of the keep network's own-trajectory examples (H165 to H172).

The recurrent replay follows `KeepExamples::loss_of` of `rust/src/train/production_triplet.rs`.
The keep network and its document-wide target are extra adaptations to S2 Algorithm 3; its loss
reads detached inputs and reaches no other parameter.
"""

from dataclasses import dataclass

import numpy as np
import torch

from dre.head.coverage import compatibility, maximum_matching
from dre.head.keep import KEEP_UNITS, keep_loss, keep_mask


@dataclass
class KeepRecord:
    """One call of one trajectory as the keep network read it, with its labels."""

    slots: torch.Tensor  # [N] creation indices of the slots read, increasing
    inputs: torch.Tensor  # [N, keep_input_width]
    labels: torch.Tensor  # [N, 3] 1 where the unit's label says right
    known: torch.Tensor  # [N, 3] 1 where the unit was offered
    right: torch.Tensor  # [N, 8] subsets of the selected commit mask
    prefixes: torch.Tensor  # [N, 3, 3] bool, the offered units' ranked prefixes on the call
    checked: torch.Tensor  # [N, 3] bool, the prefixes that are set examples
    labelled: int
    has_sets: bool


def _best_assignment(weights):
    """Rectangular shortest augmenting path assignment; zero-weight edges can go unused."""
    swap = weights.shape[0] > weights.shape[1]
    weights = weights.T if swap else weights
    m, n = weights.shape
    u, v = np.zeros(m), np.zeros(n)
    columns, rows = np.full(m, -1), np.full(n, -1)
    all_columns = np.arange(n)
    for first in range(m):
        # Find the cheapest alternating path to a free column in reduced costs.
        start = first
        remaining = all_columns
        distance, parent = np.full(n, np.inf), np.empty(n, dtype=int)
        seen = []
        best = 0.
        while True:
            trial = best - weights[start, remaining] - u[start] - v[remaining]
            better = trial < distance[remaining]
            at = remaining[better]
            distance[at] = trial[better]
            parent[at] = start
            best = distance[remaining].min()
            ties = remaining[distance[remaining] == best]
            free = ties[rows[ties] == -1]
            if free.size:
                end = free[0]
                break
            j = ties[0]
            seen.append(j)
            start = rows[j]
            remaining = remaining[remaining != j]
        # The path is tight after updating the row and column potentials.
        u[first] += best
        for col in seen:
            delta = best - distance[col]
            u[rows[col]] += delta
            v[col] -= delta
        while end != -1:
            row = parent[end]
            rows[end] = row
            end, columns[row] = columns[row], end
    return zip(columns, range(m), strict=True) if swap else enumerate(columns)


def keep_targets(slots, held, drawn, offered, scores, facts, no_relation):
    """One jointly feasible commit vector; tied structural optima compete by keep loss."""
    targets = [0] * len(slots)
    if not any(offered):
        return targets
    closing = {i for i, (values, offer) in enumerate(zip(drawn, offered, strict=True))
               if offer & 1 and values[0] == no_relation}
    if not facts:
        for i in closing:
            targets[i] = 1
        return targets
    edges = compatibility(held, facts, no_relation)
    compatible_slots = [slot for slot, neighbours in enumerate(edges) if neighbours]
    capacity = min(len(compatible_slots), len(facts))
    if closing and capacity == len(facts) and maximum_matching(edges, len(facts))[1] == len(facts):
        for i in closing:
            targets[i] = 1
    if not capacity:
        return targets

    at_slot = dict(zip(slots, range(len(slots)), strict=True))
    # Separate the priorities by the maximum contribution of all lower ones:
    # distinct facts, then already complete slots, then newly committed units.
    complete_value = capacity * (KEEP_UNITS + 1) + 1
    fact_value = capacity * (complete_value + KEEP_UNITS + 1) + 1
    # Extra adaptation: use the frozen model's best acceptable commit vector
    # rather than enumerating all distinct acceptable vectors for a marginal loss.
    # Each vector's BCE savings are additive; their entire range is less than one structural point.
    loss_scale = 1 + 2 * sum(max(map(abs, row)) for row in scores)
    weights = np.zeros((len(compatible_slots), len(facts)))
    masks = np.zeros(weights.shape, dtype=np.uint8)
    for row, slot in enumerate(compatible_slots):
        values = held[slot]
        i = at_slot.get(slot)
        complete = all(value is not None for value in values)
        base = fact_value + complete * complete_value
        neighbours = edges[slot]
        if i is None or not offered[i]:
            weights[row, neighbours] = base
        elif i in closing:
            close = targets[i]
            weights[row, neighbours] = base - close * (1 + scores[i][1] / loss_scale)
        else:
            proposal = tuple(draw if value is None else value for value, draw in zip(values, drawn[i], strict=True))
            for fact in neighbours:
                mask = keep_mask(facts[fact], proposal, offered[i])
                masks[row, fact] = mask
                weights[row, fact] = base + mask.bit_count() + scores[i][mask] / loss_scale

    for row, fact in _best_assignment(weights):
        if weights[row, fact]:
            i = at_slot.get(compatible_slots[row])
            if i is not None:
                targets[i] = int(masks[row, fact])
    return targets


def label_call(*, slots, inputs, held, drawn, offered, scores, prefixes, checked, facts, no_relation):
    """Keep (or defer) whole offered units jointly across one frozen document-call."""
    targets = keep_targets(slots, held, drawn, offered, scores, facts, no_relation)
    labels, known, right_sets = [], [], []
    labelled, has_sets = 0, False
    for offer, target in zip(offered, targets, strict=True):
        count = offer.bit_count()
        labelled += count
        has_sets |= count > 1
        labels.append([target >> unit & 1 for unit in range(KEEP_UNITS)])
        known.append([offer >> unit & 1 for unit in range(KEEP_UNITS)])
        right_sets.append([not (mask & ~target) for mask in range(1 << KEEP_UNITS)])

    def tensor(rows):
        return torch.tensor(rows, device=inputs.device, dtype=inputs.dtype).reshape(len(slots), -1)

    return KeepRecord(torch.tensor(slots, device=inputs.device), inputs.detach(),
                      tensor(labels), tensor(known), tensor(right_sets),
                      prefixes.detach().bool(), checked.detach().bool(), labelled, has_sets)


def replay_keep_loss(network, trajectories):
    """The unit and set losses of whole trajectories (`loss_of`).

    Every trajectory is replayed call by call, all of them together by call: a slot's state starts
    at the network's learned initial vector, a call's slots read the states from before it and
    update them, and the others' mean is taken within their trajectory, so the gradient runs
    through the states. `keep` sums each document's label mean; the caller divides by the
    logical document count, so physical microbatch splits do not change its weighting.
    """
    trajectories = [calls for calls in trajectories if calls]
    zero = network.initial.new_zeros(())
    labels = [sum(record.labelled for record in calls) for calls in trajectories]
    labelled = sum(labels)
    if labelled == 0:
        return {"keep_units": zero, "keep_sets": zero, "keep": zero, "keep_labelled": 0}
    first, total = [], 0
    for calls in trajectories:
        first.append(total)
        total += max(int(record.slots.max()) + 1 for record in calls)
    states = network.initial.unsqueeze(0).expand(total, -1)
    units = sets = mean = zero
    bits = 1 << torch.arange(KEEP_UNITS, device=states.device)
    for call in range(max(len(calls) for calls in trajectories)):
        present = [(position, calls[call]) for position, calls in enumerate(trajectories) if call < len(calls)]
        at = torch.cat([record.slots + first[position] for position, record in present])
        groups = torch.cat([torch.full_like(record.slots, group) for group, (_, record) in enumerate(present)])

        def joined(name):
            return torch.cat([getattr(record, name) for _, record in present])

        read = network(joined("inputs"), states[at], groups)
        known = joined("known")
        labels_here = joined("labels")
        units = units + keep_loss(read.logits, labels_here, known)
        divisor = torch.cat([known.new_full((len(record.slots), 1), max(labels[position], 1))
                             for position, record in present])
        mean = mean + keep_loss(read.logits, labels_here, known / divisor)
        # A checked set comes from a slot with multiple offered units. The
        # single-unit calls still advance the memory for later labels.
        if any(record.has_sets for _, record in present):
            prefixes, checked = joined("prefixes"), joined("checked")
            rows = torch.arange(len(at), device=states.device).repeat_interleave(prefixes.shape[1])
            logits = network.check_sets(read, rows, prefixes.flatten(0, 1)).reshape(len(at), -1)
            weights = checked * known.sum(-1, keepdim=True) / checked.sum(-1, keepdim=True).clamp_min(1)
            targets = joined("right").gather(-1, (prefixes * bits).sum(-1))
            sets = sets + keep_loss(logits, targets, weights)
            mean = mean + keep_loss(logits, targets, weights / divisor)
        states = states.index_copy(0, at, read.state)
    return {"keep_units": units, "keep_sets": sets,
            "keep": mean, "keep_labelled": labelled}
