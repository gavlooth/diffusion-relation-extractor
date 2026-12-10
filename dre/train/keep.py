"""Labels and recurrent replay of detached own-trajectory keep examples (H169–H172)."""

from dataclasses import dataclass

import torch

from dre.head.keep import keep_loss, keep_target, reopen_target, right_together, slots_that_can_close


@dataclass
class KeepRecord:
    slots: torch.Tensor
    inputs: torch.Tensor
    offered: torch.Tensor
    labels: torch.Tensor
    known: torch.Tensor
    right: torch.Tensor
    checked: torch.Tensor
    reopen_labels: torch.Tensor
    reopen_known: torch.Tensor


def label_call(*, slots, inputs, held, drawn, alone, prefixes, reopenable, facts, no_relation):
    """Labels depend on state and truth, never on a keep decision's selected fields."""
    device, dtype = inputs.device, inputs.dtype
    can_close, facts_fit = slots_that_can_close(held, facts, no_relation)
    labels, known, all_right, reopen_labels, reopen_known = [], [], [], [], []
    for slot, old, values, logs, reopen in zip(slots.tolist(), held, drawn, alone, reopenable):
        offered = sum(1 << f for f, value in enumerate(logs) if value is not None)
        if values[0] == no_relation:
            right = (1 << 32) - 1 if can_close[slot] else 0
            target = offered if can_close[slot] else 0
        else:
            right = right_together(old, values, facts, offered)
            target, _ = keep_target(right, logs)
        labels.append([bool(target >> f & 1) for f in range(5)])
        known.append([value is not None for value in logs])
        all_right.append([bool(right >> mask & 1) for mask in range(32)])
        reopen_mask = sum(1 << f for f, value in enumerate(reopen) if value)
        reopened = reopen_target(old, facts, reopen_mask, no_relation, facts_fit) if reopen_mask else None
        reopen_labels.append([reopened is not None and bool(reopened >> f & 1) for f in range(5)])
        reopen_known.append([reopened is not None and bool(reopen_mask >> f & 1) for f in range(5)])
    tensor = lambda data: torch.tensor(data, device=device, dtype=dtype).reshape(len(slots), -1)
    offered = tensor(known).bool()
    return KeepRecord(slots, inputs.detach(), offered, tensor(labels), tensor(known), tensor(all_right),
                      prefixes.detach().bool(), tensor(reopen_labels), tensor(reopen_known))


def replay_keep_loss(network, trajectories):
    """One state per creation slot; gradient runs through calls, not into the denoiser."""
    zero = network.initial.sum() * 0
    fields = sets = reopen = zero
    labelled = 0
    for trajectory in trajectories:
        count = max((int(record.slots.max()) + 1 for record in trajectory if record.slots.numel()), default=0)
        states = network.initial.unsqueeze(0).expand(count, -1)
        for record in trajectory:
            groups = torch.zeros(len(record.slots), dtype=torch.long, device=states.device)
            read = network(record.inputs, states[record.slots], groups)
            states = states.index_copy(0, record.slots, read.state)
            fields = fields + keep_loss(read.logits, record.labels, record.known)
            reopen = reopen + keep_loss(read.reopen, record.reopen_labels, record.reopen_known)
            # The detached call's ranked prefixes, not a new order under updated logits.
            n, prefixes, _ = record.checked.shape
            rows = torch.arange(n, device=states.device).repeat_interleave(prefixes)
            logits = network.check_sets(read, rows, record.checked.flatten(0, 1)).reshape(n, prefixes)
            bits = 1 << torch.arange(5, device=states.device)
            masks = (record.checked * bits).sum(-1)
            active = record.checked.any(-1) & (record.offered.sum(-1, keepdim=True) > 1)
            weight = active * record.offered.sum(-1, keepdim=True) / active.sum(-1, keepdim=True).clamp_min(1)
            sets = sets + keep_loss(logits, record.right.gather(-1, masks), weight)
            labelled += int(record.known.sum())
    return {'keep_fields': fields, 'keep_sets': sets, 'keep_reopen': reopen,
            'keep': (fields + sets + reopen) / max(labelled, 1), 'keep_labelled': labelled}
