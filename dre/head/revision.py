"""One learned pre-draw choice of held fields per document.

Extra adaptation to S1/S2: a learned transition policy, not an output scorer.
The circuit still samples and scores the selected replacement.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from dre.encoder.kron_hola import RmsNorm
from dre.head.coverage import compatibility, maximum_matching
from dre.head.memory import scalar_lift_width
from dre.head.rules import HeldScope


REVISION_KINDS = (("held_supplied_present", 15), ("previous_attempt", 12), ("level", 1), ("log_call", 1))


def group_masks(held, supplied, no_relation):
    """Leave alone, subject pair, object pair, whole fact; duplicate groups occur once."""
    free = sum(1 << f for f, (value, fixed) in enumerate(zip(held, supplied, strict=True))
               if value is not None and not fixed)
    return list(_action_masks(free, held[0] not in (None, no_relation)))


def _action_masks(free, positive):
    subject = (free & 6) * positive
    object_ = (free & 24) * positive
    return (free * 0, subject - 1 * (subject == 0), object_ - 1 * (object_ == 0),
            free - (free + 1) * ((free == 0) | (free == subject) | (free == object_)))


def revision_targets(held, supplied, facts, no_relation):
    """Which scopes give the document strictly more distinct feasible gold facts."""
    targets = [(False, False, False)] * len(held)
    if not held or not facts:
        return targets
    edges = compatibility(held, facts, no_relation)
    owners, covered = maximum_matching(edges, len(facts))
    if covered == min(len(held), len(facts)):
        return targets

    # A release only adds edges at one slot. It can gain exactly one fact iff
    # a new edge joins both sides of an augmenting path in the frozen graph.
    # The two reachable sets cannot intersect in a maximum matching.
    assigned = {slot: fact for fact, slot in enumerate(owners) if slot >= 0}
    from_free_slot = set(range(len(held))) - assigned.keys()
    pending = list(from_free_slot)
    while pending:
        for fact in edges[pending.pop()]:
            slot = owners[fact]
            if slot not in from_free_slot:
                from_free_slot.add(slot)
                pending.append(slot)
    to_free_fact = {fact for fact, owner in enumerate(owners) if owner < 0}
    by_fact = [[] for _ in facts]
    for slot, neighbours in enumerate(edges):
        if slot not in from_free_slot:
            for fact in neighbours:
                by_fact[fact].append(slot)
    pending = list(to_free_fact)
    while pending:
        for slot in by_fact[pending.pop()]:
            fact = assigned[slot]
            if fact not in to_free_fact:
                to_free_fact.add(fact)
                pending.append(fact)

    reachable = [facts[fact] for fact in to_free_fact]
    gain = {}
    for slot in from_free_slot:
        values = held[slot]
        right = []
        for mask in group_masks(values, supplied[slot], no_relation)[1:]:
            if mask <= 0:
                right.append(False)
                continue
            shown = tuple(None if mask >> f & 1 else value for f, value in enumerate(values))
            if shown not in gain:
                gain[shown] = shown[0] != no_relation and any(fact.agrees(shown) for fact in reachable)
            right.append(gain[shown])
        targets[slot] = tuple(right)
    return targets


class RevisionNetwork(nn.Module):
    """Normalised content projections, slot and document memories, widened scalar groups and the
    raw scalars. Content vectors reach the readout only through their normalisation.

    Outputs choose evidence to release, never scores of extracted facts.
    """

    def __init__(self, hidden, slot_memory=512, document_memory=512):
        super().__init__()
        self.hidden = hidden
        self.vector_widths = (hidden,) * 11 + (slot_memory, document_memory)
        self.scalar_widths = tuple(size for _, size in REVISION_KINDS)
        scalar_width = max(self.scalar_widths)
        # 48 channels for a group of three or more values, 32 for one or two (owner, 2026-12-13, sized
        # by cost), at head width 512; the raw scalars stay beside the lifts.
        lifts = [scalar_lift_width(48 if size > 2 else 32, hidden, scalar_width)
                 for size in self.scalar_widths]
        self.norms = nn.ModuleList(RmsNorm(size, 1e-5) for size in self.vector_widths)
        self.content = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(11))
        self.widen = nn.ModuleList(nn.Sequential(nn.Linear(size, lift), nn.GELU(),
                                                nn.Linear(lift, lift), nn.GELU())
                                   for size, lift in zip(self.scalar_widths, lifts, strict=True))
        self.input_width = sum(self.vector_widths) + sum(self.scalar_widths)
        self.width = hidden + slot_memory + document_memory + len(self.scalar_widths) * scalar_width
        first_input_width = (slot_memory + document_memory + sum(lifts)
                             + len(self.content) * hidden + sum(self.scalar_widths))
        self.first = nn.Linear(first_input_width, self.width)
        self.second = nn.Linear(self.width, self.width)
        self.output = nn.Linear(self.width, 4)

    def forward(self, inputs, masks):
        vectors, scalars = inputs.split((sum(self.vector_widths), sum(self.scalar_widths)), -1)
        vector_blocks = vectors.split(self.vector_widths, -1)
        parts = [norm(block) for norm, block in zip(self.norms, vector_blocks, strict=True)]
        content_count = len(self.content)
        blocks = [F.gelu(layer(block)) for layer, block in zip(self.content, parts[:content_count], strict=True)]
        blocks.extend(parts[content_count:])
        blocks.extend(widen(block) for widen, block in zip(self.widen, scalars.split(self.scalar_widths, -1), strict=True))
        blocks.append(scalars)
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
    counts: tuple[int, ...]
    leave: torch.Tensor


def _scope_margins(logits):
    """Put all scopes on the same scale: their logit relative to leaving that slot alone."""
    return logits[:, 1:] - logits[:, :1]


def _call_logsumexp(margins, calls, leave):
    # One leave-alone action per document-call, not one per slot.
    peak = leave.scatter_reduce(0, calls, margins.detach().amax(-1), reduce="amax")
    weights = (margins - peak[calls, None]).exp().sum(-1)
    return (leave - peak).exp().scatter_add(0, calls, weights).log() + peak


def revision_loss(network, records, documents):
    """Per-document means, raw loss sum and labelled document-call count."""
    if not records:
        zero = network.output.weight.new_zeros(())
        return zero.expand(documents), zero, 0
    inputs = torch.cat([record.inputs for record in records])
    masks = torch.cat([record.masks for record in records])
    right = torch.cat([record.right for record in records])
    rows = torch.cat([record.rows for record in records])
    leave = torch.cat([record.leave for record in records])
    logits = _scope_margins(network(inputs, masks))
    counts = rows.new_tensor([count for record in records for count in record.counts])
    calls = torch.arange(len(rows), device=rows.device).repeat_interleave(counts, output_size=len(inputs))
    zero = logits.new_zeros(len(rows))
    losses = (_call_logsumexp(logits, calls, zero) -
              _call_logsumexp(logits.masked_fill(~right, -torch.inf), calls, zero.masked_fill(~leave, -torch.inf)))
    totals = losses.new_zeros(documents).index_add(0, rows, losses)
    counts = torch.bincount(rows, minlength=documents)
    return totals / counts.clamp_min(1), losses.sum(), len(rows)


def chosen_scopes(logits, masks, slots, rows):
    """Choose one positive-margin scope per row, retaining the first slot and action on ties."""
    scores, at = _scope_margins(logits).max(-1, keepdim=True)
    chosen = masks.gather(1, at + 1)
    result, best = [None] * rows, [0.] * rows
    for (row, slot), (score, bits) in zip(slots, torch.cat((scores, chosen), -1).tolist(), strict=True):
        if score > best[row]:
            best[row] = score
            mask = int(bits)
            result[row] = HeldScope(slot, tuple(bool(mask >> f & 1) for f in range(5)))
    return result


def revision_inputs(process, frame, document_memory, span_source, *, eligible_rows=None):
    """Held/returned text, boundary tokens, slot history and document memory."""
    if eligible_rows is None:
        active_rows = [not done for done in process.done]
    else:
        active_rows = [not done and bool(enabled)
                       for done, enabled in zip(process.done, eligible_rows, strict=True)]
    if not any(active_rows):
        return None
    host_values, host_supplied = frame.observations
    active = torch.tensor(active_rows)
    addresses = (active[:, None] & ((host_values >= 0) & ~host_supplied).any(-1)).nonzero()
    if not len(addresses):
        return None
    source = process.encoded.h_final
    device = source.device
    row_at, slot_at = addresses.to(device).unbind(1)
    current = process.state.values[row_at, slot_at]
    supplied = process.state.supplied[row_at, slot_at]
    returned = process.retry_values[row_at, slot_at]
    no_relation = process.model.no_relation

    def content(values):
        relation = values[:, 0]
        vector = process.encoded.relations[relation.clamp_min(0)].masked_fill((relation < 0)[:, None], 0.)
        spans, _, _ = span_source.pool_spans(row_at, values[:, 1:].unflatten(-1, (2, 2)), relation != no_relation)
        return vector, *spans.unbind(1)

    present = current >= 0
    endpoint_present = present[:, 1:] & (current[:, :1] != no_relation)
    boundary = span_source.boundary_means(row_at, current[:, 1:], endpoint_present)
    blocks = [frame.hidden[row_at, slot_at], *content(current), *boundary.unbind(1), *content(returned)]
    memory = process.model.keep.previous_states(process.keep_memory[row_at, slot_at], process.keep_fresh[row_at, slot_at])
    attempt = process.retry_fields[row_at, slot_at]
    flags = torch.cat((present, supplied, present[:, :1], endpoint_present), -1).to(source.dtype)
    history = torch.cat((attempt, process.keep_decisions[row_at, slot_at], process.retry_accepted[row_at, slot_at, None],
                         attempt.any(-1, keepdim=True)), -1)
    progress = source.new_tensor([[level, math.log1p(call)]
                                 for level, call in zip(process.levels, process.calls, strict=True)])[row_at]
    blocks.extend((memory, document_memory[row_at], flags, history, progress))
    free = ((present & ~supplied) * (1 << torch.arange(current.shape[1], device=device))).sum(-1)
    masks = torch.stack(_action_masks(free, (current[:, 0] >= 0) & (current[:, 0] != no_relation)), -1)
    held = [[list(None if v < 0 else v for v in slot) for slot in row[:count]]
            for row, count in zip(host_values.tolist(), process.counts, strict=True)]
    return RevisionExamples(torch.cat(blocks, -1).detach(), masks,
                            [tuple(address) for address in addresses.tolist()], held, host_supplied.tolist())
