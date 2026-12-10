"""Labels and recurrent replay of the keep network's own-trajectory examples (H165 to H172).

Ports `KeepExamples::record` and `KeepExamples::loss_of` of `rust/src/train/production_triplet.rs`.
The keep network is an extra adaptation (an architectural deviation from S2 Algorithm 3); its loss
reads detached inputs and reaches no other parameter.
"""

from dataclasses import dataclass

import torch

from dre.head.keep import keep_loss, keep_target, reopen_target, right_together, slots_that_can_close


@dataclass
class KeepRecord:
    """One call of one trajectory as the keep network read it, with its labels."""

    slots: torch.Tensor  # [N] creation indices of the slots read, increasing
    inputs: torch.Tensor  # [N, keep_input_width]
    labels: torch.Tensor  # [N, 5] 1 where the field's label says right
    known: torch.Tensor  # [N, 5] 1 where the field was offered
    right: torch.Tensor  # [N, 32] 1 where the field mask is right together
    prefixes: torch.Tensor  # [N, 5, 5] bool, the offered fields' ranked prefixes on the call
    checked: torch.Tensor  # [N, 5] bool, the prefixes that are set examples
    reopen_labels: torch.Tensor  # [N, 5] 1 where a held field is labelled reopen
    reopen_known: torch.Tensor  # [N, 5] 1 where that label is known


def label_call(*, slots, inputs, held, drawn, alone, prefixes, checked, reopenable, facts, no_relation):
    """The labels of one document's slots read on one call (`KeepExamples::record`).

    `held` holds every slot of the document before the draw; `slots[i]` indexes it. A label is a
    function of the held values, the drawn values, their read log probabilities and the labelled
    facts alone, never of the keep decision taken on the call (H169).
    """
    can_close, facts_fit = slots_that_can_close(held, facts, no_relation)
    labels, known, right_sets, reopen_labels, reopen_known = [], [], [], [], []
    for slot, values, logs, reopen in zip(slots.tolist(), drawn, alone, reopenable, strict=True):
        offered = sum(1 << field for field, value in enumerate(logs) if value is not None)
        if offered == 0:
            right, target = 0, 0
        elif values[0] == no_relation:
            # Every set of the offered fields takes the slot's one EMPTY label.
            right = (1 << 32) - 1 if can_close[slot] else 0
            target = offered if can_close[slot] else 0
        else:
            right = right_together(held[slot], values, facts, offered)
            target, _ = keep_target(right, logs)
        labels.append([target >> field & 1 for field in range(5)])
        known.append([offered >> field & 1 for field in range(5)])
        right_sets.append([right >> mask & 1 for mask in range(32)])
        mask = sum(1 << field for field, value in enumerate(reopen) if value)
        reopened = reopen_target(held[slot], facts, mask, no_relation, facts_fit) if mask else None
        reopen_labels.append([0 if reopened is None else reopened >> field & 1 for field in range(5)])
        reopen_known.append([0 if reopened is None else mask >> field & 1 for field in range(5)])

    def tensor(rows):
        return torch.tensor(rows, device=inputs.device, dtype=inputs.dtype).reshape(len(slots), -1)

    return KeepRecord(slots, inputs.detach(), tensor(labels), tensor(known), tensor(right_sets),
                      prefixes.detach().bool(), checked.detach().bool(), tensor(reopen_labels), tensor(reopen_known))


def replay_keep_loss(network, trajectories):
    """The field, set and reopen losses of whole trajectories (`loss_of`).

    Every trajectory is replayed call by call, all of them together by call: a slot's state starts
    at the network's learned initial vector, a call's slots read the states from before it and
    update them, and the others' mean is taken within their trajectory, so the gradient runs
    through the states. `keep` is the sum divided by the number of known field and reopen labels.
    """
    trajectories = [calls for calls in trajectories if calls]
    zero = network.initial.sum() * 0
    labelled = sum(int(record.known.sum() + record.reopen_known.sum()) for calls in trajectories for record in calls)
    if labelled == 0:
        return {"keep_fields": zero, "keep_sets": zero, "keep_reopen": zero, "keep": zero, "keep_labelled": 0}
    first, total = [], 0
    for calls in trajectories:
        first.append(total)
        total += max(int(record.slots.max()) + 1 for record in calls)
    states = network.initial.unsqueeze(0).expand(total, -1)
    fields = sets = reopen = zero
    bits = 1 << torch.arange(5, device=states.device)
    for call in range(max(len(calls) for calls in trajectories)):
        present = [(position, calls[call]) for position, calls in enumerate(trajectories) if call < len(calls)]
        at = torch.cat([record.slots + first[position] for position, record in present])
        groups = torch.cat([torch.full_like(record.slots, group) for group, (_, record) in enumerate(present)])

        def joined(name):
            return torch.cat([getattr(record, name) for _, record in present])

        read = network(joined("inputs"), states[at], groups)
        known = joined("known")
        fields = fields + keep_loss(read.logits, joined("labels"), known)
        reopen = reopen + keep_loss(read.reopen, joined("reopen_labels"), joined("reopen_known"))
        # The recorded call's ranked prefixes, not a new ranking under the replayed logits. Per slot
        # the mean over its examples times its number of offered fields (`keep_set_loss`).
        prefixes, checked = joined("prefixes"), joined("checked")
        rows = torch.arange(len(at), device=states.device).repeat_interleave(prefixes.shape[1])
        logits = network.check_sets(read, rows, prefixes.flatten(0, 1)).reshape(len(at), -1)
        weights = checked * known.sum(-1, keepdim=True) / checked.sum(-1, keepdim=True).clamp_min(1)
        sets = sets + keep_loss(logits, joined("right").gather(-1, (prefixes * bits).sum(-1)), weights)
        states = states.index_copy(0, at, read.state)
    return {"keep_fields": fields, "keep_sets": sets, "keep_reopen": reopen,
            "keep": (fields + sets + reopen) / labelled, "keep_labelled": labelled}
