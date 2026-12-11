"""Labels and recurrent replay of the keep network's own-trajectory examples (H165 to H172).

Ports `KeepExamples::record` and `KeepExamples::loss_of` of `rust/src/train/production_triplet.rs`.
The keep network is an extra adaptation (an architectural deviation from S2 Algorithm 3); its loss
reads detached inputs and reaches no other parameter.
"""

from dataclasses import dataclass

import torch

from dre.head.keep import KEEP_UNITS, keep_loss, keep_target, right_together, slots_that_can_close


@dataclass
class KeepRecord:
    """One call of one trajectory as the keep network read it, with its labels."""

    slots: torch.Tensor  # [N] creation indices of the slots read, increasing
    inputs: torch.Tensor  # [N, keep_input_width]
    labels: torch.Tensor  # [N, 3] 1 where the unit's label says right
    known: torch.Tensor  # [N, 3] 1 where the unit was offered
    right: torch.Tensor  # [N, 8] 1 where the unit mask is right together
    prefixes: torch.Tensor  # [N, 3, 3] bool, the offered units' ranked prefixes on the call
    checked: torch.Tensor  # [N, 3] bool, the prefixes that are set examples
    labelled: int
    has_sets: bool


def label_call(*, slots, inputs, held, drawn, alone, prefixes, checked, facts, no_relation):
    """The labels of one document's slots read on one call (`KeepExamples::record`).

    `held` holds every slot of the document before the draw; `slots[i]` indexes it. A label is a
    function of the held values, the drawn values, their read log probabilities and the labelled
    facts alone, never of the keep decision taken on the call (H169).
    """
    can_close, _ = slots_that_can_close(held, facts, no_relation)
    labels, known, right_sets = [], [], []
    labelled, has_sets = 0, False
    for slot, values, logs in zip(slots.tolist(), drawn, alone, strict=True):
        offered = sum(1 << unit for unit, value in enumerate(logs) if value is not None)
        count = offered.bit_count()
        labelled += count
        has_sets |= count > 1
        if offered == 0:
            right, target = 0, 0
        elif values[0] == no_relation:
            # Every set of the offered units takes the slot's one EMPTY label.
            right = (1 << (1 << KEEP_UNITS)) - 1 if can_close[slot] else 0
            target = offered if can_close[slot] else 0
        else:
            right = right_together(held[slot], values, facts, offered)
            target, _ = keep_target(right, logs)
        labels.append([target >> unit & 1 for unit in range(KEEP_UNITS)])
        known.append([offered >> unit & 1 for unit in range(KEEP_UNITS)])
        right_sets.append([right >> mask & 1 for mask in range(1 << KEEP_UNITS)])

    def tensor(rows):
        return torch.tensor(rows, device=inputs.device, dtype=inputs.dtype).reshape(len(slots), -1)

    return KeepRecord(slots, inputs.detach(), tensor(labels), tensor(known), tensor(right_sets),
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
