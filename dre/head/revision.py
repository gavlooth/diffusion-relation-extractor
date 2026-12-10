"""One pre-draw choice of held fields to try again.

Extra adaptation to S1/S2: a learned transition policy, not an output scorer.
The circuit still samples and scores content; `accepts_retry` is unchanged.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from dre.encoder.kron_hola import RmsNorm
from dre.head.keep import pool_spans
from dre.head.rules import HeldScope


REVISION_KINDS = (("held_supplied_present", 15), ("previous_attempt", 12), ("level", 1), ("log_call", 1))


def group_masks(held, supplied, no_relation):
    """Leave alone, subject pair, object pair, whole fact; duplicate groups occur once."""
    masks = [0, -1, -1, -1]
    seen = {0}
    for action, members in enumerate(((1, 2), (3, 4), tuple(range(5))), 1):
        if action < 3 and held[0] in (None, no_relation):
            continue
        mask = sum(1 << f for f in members if held[f] is not None and not supplied[f])
        if mask not in seen:
            masks[action] = mask
            seen.add(mask)
    return masks


def revision_target(held, supplied, facts, no_relation, *, fully_labelled, facts_fit=True):
    """All tied smallest legal removals. Unknown inventories and impossible repairs have no label.

    Endpoint aliases are tested as pairs, never as independent boundary alternatives.
    A held EMPTY is right when the frozen document can already cover its labelled facts.
    """
    if not fully_labelled:
        return None
    masks = group_masks(held, supplied, no_relation)
    if held[0] == no_relation:
        action = 0 if facts_fit else 3
        return [i == action for i in range(4)] if masks[action] >= 0 else None
    if any(fact.agrees(held) for fact in facts):
        return [True, False, False, False]
    right = []
    for action, mask in enumerate(masks):
        if mask <= 0:
            continue
        shown = [None if mask >> f & 1 else value for f, value in enumerate(held)]
        if any(fact.agrees(shown) for fact in facts):
            right.append(action)
    if not right:
        return None
    smallest = min(masks[action].bit_count() for action in right)
    return [action in right and masks[action].bit_count() == smallest for action in range(4)]


class RevisionNetwork(nn.Module):
    """Normalised role-specific content transforms and independently widened scalar kinds.

    Both shared hidden layers retain their full memory/scalar concatenation width.
    Outputs choose evidence to release, never scores of extracted facts.
    """

    def __init__(self, hidden, slot_memory=512, document_memory=512):
        super().__init__()
        self.hidden = hidden
        self.vector_widths = (hidden,) * 11 + (slot_memory, document_memory)
        self.scalar_widths = tuple(size for _, size in REVISION_KINDS)
        scalar_width = max(self.scalar_widths)
        self.norms = nn.ModuleList(RmsNorm(size, 1e-5) for size in self.vector_widths)
        self.content = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(11))
        self.widen = nn.ModuleList(nn.Sequential(nn.Linear(size, scalar_width), nn.GELU(),
                                                nn.Linear(scalar_width, scalar_width), nn.GELU())
                                   for size in self.scalar_widths)
        self.input_width = sum(self.vector_widths) + sum(self.scalar_widths)
        self.width = hidden + slot_memory + document_memory + len(self.scalar_widths) * scalar_width
        self.first = nn.Linear(self.width, self.width)
        self.second = nn.Linear(self.width, self.width)
        self.output = nn.Linear(self.width, 4)

    def forward(self, inputs, masks):
        vectors, scalars = inputs.split((sum(self.vector_widths), sum(self.scalar_widths)), -1)
        parts = [norm(block) for norm, block in zip(self.norms, vectors.split(self.vector_widths, -1), strict=True)]
        content = sum(F.gelu(layer(block)) for layer, block in zip(self.content, parts[:11], strict=True))
        blocks = [content, *parts[11:]]
        blocks.extend(widen(block) for widen, block in zip(self.widen, scalars.split(self.scalar_widths, -1), strict=True))
        logits = self.output(F.gelu(self.second(F.gelu(self.first(torch.cat(blocks, -1))))))
        return logits.masked_fill(masks < 0, -torch.inf)


@dataclass
class RevisionExamples:
    inputs: torch.Tensor
    masks: torch.Tensor
    slots: list[tuple[int, int]]
    held: list
    supplied: list


@dataclass
class RevisionRecord:
    inputs: torch.Tensor
    masks: torch.Tensor
    right: torch.Tensor
    rows: torch.Tensor


def revision_loss(network, records, documents):
    """Per-document label means, raw loss sum and labelled decision count."""
    zero = network.output.weight.sum() * 0
    if not records:
        return zero.expand(documents), zero, 0
    inputs = torch.cat([record.inputs for record in records])
    masks = torch.cat([record.masks for record in records])
    right = torch.cat([record.right for record in records])
    rows = torch.cat([record.rows for record in records])
    logits = network(inputs, masks)
    losses = logits.logsumexp(-1) - logits.masked_fill(~right, -torch.inf).logsumexp(-1)
    totals = losses.new_zeros(documents).index_add(0, rows, losses)
    counts = torch.bincount(rows, minlength=documents)
    return totals / counts.clamp_min(1), losses.sum(), len(inputs)


def chosen_scopes(logits, masks, slots, rows):
    result = [[] for _ in range(rows)]
    for (row, slot), action, own in zip(slots, logits.argmax(-1).tolist(), masks.tolist(), strict=True):
        mask = own[action]
        if mask > 0:
            result[row].append(HeldScope(slot, tuple(bool(mask >> f & 1) for f in range(5))))
    return result


def revision_inputs(process, frame, held, supplied, document_memory):
    """Explicit held/returned text, boundary tokens, slot history and document memory.

    Missing endpoints use zero vectors and explicit presence flags; no sampled value
    is substituted for a missing member. Input graphs stop at the policy, as for keep.
    """
    addresses = [(row, slot) for row, own in enumerate(held)
                 if not process.done[row]
                 for slot, values in enumerate(own)
                 if any(value is not None and not fixed for value, fixed in zip(values, supplied[row][slot], strict=True))]
    if not addresses:
        return None
    source = process.encoded.h_final
    device = source.device
    row_at = torch.tensor([row for row, _ in addresses], device=device)
    slot_at = torch.tensor([slot for _, slot in addresses], device=device)
    zero = source.new_zeros(source.shape[-1])
    current = [held[row][slot] for row, slot in addresses]
    returned = [process.retry_values[row, slot].tolist() if slot < process.retry_values.shape[1] else [-1] * 5
                for row, slot in addresses]

    def relation(values):
        return torch.stack([zero if own[0] is None or own[0] < 0 else process.encoded.relations[own[0]] for own in values])

    def spans(values, start):
        return pool_spans(source, [process._span(row, [(-1 if v is None else v) for v in own[start:start + 2]])
                                  if own[0] != process.model.no_relation else None
                                  for (row, _), own in zip(addresses, values, strict=True)])

    blocks = [frame.hidden[row_at, slot_at], relation(current), spans(current, 1), spans(current, 3)]
    for field in range(1, 5):
        vectors = []
        for (row, _), own in zip(addresses, current, strict=True):
            value = own[field]
            points = process.encoded.boundary_points[row].get(value, ()) if value is not None else ()
            tokens = sorted({point.token for point in points if point.token < source.shape[1]})
            vectors.append(source[row, tokens].mean(0) if tokens and own[0] != process.model.no_relation else zero)
        blocks.append(torch.stack(vectors))
    blocks.extend((relation(returned), spans(returned, 1), spans(returned, 3)))
    memory = source.new_zeros(len(addresses), process.model.keep.width)
    history, flags, progress = [], [], []
    for index, ((row, slot), own) in enumerate(zip(addresses, current, strict=True)):
        present = [v is not None for v in own]
        flags.append(present + supplied[row][slot] + [v is not None and (f == 0 or own[0] != process.model.no_relation)
                                                     for f, v in enumerate(own)])
        if slot < process.keep_memory.shape[1]:
            memory[index] = process.model.keep.previous_states(process.keep_memory[row, slot:slot + 1],
                                                               process.keep_fresh[row, slot:slot + 1])[0]
            attempt = process.retry_fields[row, slot].tolist()
            history.append(attempt + process.keep_decisions[row, slot].tolist() +
                           [float(process.retry_accepted[row, slot]), float(any(attempt))])
        else:
            memory[index] = process.model.keep.initial
            history.append([0.] * 12)
        progress.append([process.levels[row], math.log1p(process.calls[row])])
    blocks.extend((memory, document_memory[row_at], source.new_tensor(flags), source.new_tensor(history), source.new_tensor(progress)))
    masks = torch.tensor([group_masks(own, supplied[row][slot], process.model.no_relation)
                          for (row, slot), own in zip(addresses, current, strict=True)], device=device)
    return RevisionExamples(torch.cat(blocks, -1).detach(), masks, addresses, held, supplied)
