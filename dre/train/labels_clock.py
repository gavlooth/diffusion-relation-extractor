"""Fixed labels for the level clock and the choice to run the last call.

Extra decoder adaptations to S1/S2. Labels never read either learned decision.
Partial inventories are unknown. Every continuation uses the real reverse call;
the last call still accepts exactly what its circuit completion accepts (D8).
"""

from copy import copy
from dataclasses import dataclass, fields, is_dataclass, replace
import math

import torch

from dre.train.targets import placed_facts


def unresolved_curve(level, lifetimes, eligible=None):
    """Forward unresolved share, including deleted facts: mean(min(1, t / tau)).

    This is `forward_survivors`' own curve conditional on its keyed lifetimes:
    a deleted fact has every field hidden, and a survivor hides a field with t/tau.
    `eligible` counts unsupplied fields per fact, in the same source order.
    """
    weights = [5] * len(lifetimes) if eligible is None else eligible
    total = sum(weights)
    if not total:
        return None
    return sum(weight * (1. if lifetime <= level else level / lifetime)
               for lifetime, weight in zip(lifetimes, weights, strict=True)) / total


def inverse_unresolved_curve(share, lifetimes, eligible=None):
    """Exact piecewise-linear inverse; no fitted surrogate or new level meaning."""
    weights = [5] * len(lifetimes) if eligible is None else eligible
    pairs = sorted((lifetime, weight) for lifetime, weight in zip(lifetimes, weights, strict=True) if weight)
    total = sum(weight for _, weight in pairs)
    if not total:
        return None
    if not 0 <= share <= 1:
        raise ValueError('unresolved share must be in [0,1]')
    if share == 1:
        return pairs[-1][0]
    # Zero lifetimes are possible in the 24-bit keyed draw. Their fields are
    # unresolved even at zero and provide no positive-slope segment to invert.
    saturated = sum(weight for lifetime, weight in pairs if lifetime == 0)
    target = share * total
    if target <= saturated:
        return 0.
    slope = sum(weight / lifetime for lifetime, weight in pairs if lifetime > 0)
    for lifetime, weight in pairs:
        if lifetime == 0:
            continue
        candidate = (target - saturated) / slope
        if candidate <= lifetime:
            return max(0., candidate)
        saturated += weight
        slope -= weight / lifetime
    return pairs[-1][0]


def interior_level(level, target):
    """Project a label into the representable open interval (0, current level)."""
    return min(math.nextafter(level, 0.), max(math.nextafter(0., level), target))


@dataclass(frozen=True)
class ClockLabel:
    level: float
    unresolved: int
    eligible: int
    weights: tuple[int, ...]


def clock_label(*, held, supplied, facts, lifetimes, level, fully_labelled):
    """Unresolved labelled fields in a recorded successor, with missing facts included.

    The likelihood's deterministic one-to-one placement is reused. Within a role,
    correct fields must belong to one legal paired alias, not two incompatible
    mentions. Supplied fields are not prediction targets (D2/D4).
    """
    if not fully_labelled:
        return None
    values = [[None if value is None or value < 0 else value for value in slot] for slot in held]
    fixed = [[value if flag else None for value, flag in zip(slot, flags, strict=True)]
             for slot, flags in zip(values, supplied, strict=True)]
    placement = placed_facts(values, facts, supplied=fixed)
    owners = {fact: slot for slot, fact in enumerate(placement) if fact is not None}
    unresolved, eligible, weights = 0, 0, []
    for index, fact in enumerate(facts):
        if index not in owners:
            weights.append(5)
            unresolved += 5
            eligible += 5
            continue
        slot = owners[index]
        shown, flags = values[slot], supplied[slot]
        weight = 5 - sum(flags)
        weights.append(weight)
        eligible += weight
        canonical = fact.canonical
        right = int(not flags[0] and shown[0] == canonical.label)
        for members, aliases in (((1, 2), canonical.subjects), ((3, 4), canonical.objects)):
            right += max(sum(not flags[field] and shown[field] == value for field, value in zip(members, alias))
                         for alias in aliases
                         if all(not flags[field] or shown[field] == value for field, value in zip(members, alias)))
        unresolved += weight - right
    if not eligible:
        return None
    target = inverse_unresolved_curve(unresolved / eligible, lifetimes, weights)
    return ClockLabel(interior_level(level, target), unresolved, eligible, tuple(weights))


def labelled_fact_ids(values, facts, no_relation):
    """Distinct labelled identities in complete tuples, through legal role aliases."""
    wanted = [[index for index, fact in enumerate(facts) if fact.canonical.agrees(slot)]
              for slot in values if slot[0] != no_relation and all(value is not None and value >= 0 for value in slot)]
    holders = {}

    def take(slot, seen):
        for fact in wanted[slot]:
            if fact in seen:
                continue
            seen.add(fact)
            if fact not in holders or take(holders[fact], seen):
                holders[fact] = slot
                return True
        return False

    for slot in range(len(wanted)):
        take(slot, set())
    return frozenset(holders)


def _frozen(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if is_dataclass(value):
        return replace(value, **{field.name: _frozen(getattr(value, field.name)) for field in fields(value)})
    if isinstance(value, list):
        return [_frozen(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_frozen(item) for item in value)
    if isinstance(value, dict):
        return {key: _frozen(item) for key, item in value.items()}
    if isinstance(value, torch.Generator):
        return value.clone_state()
    return value


def frozen_process(process):
    """Independent mutable trajectory; immutable source/model tensors are shared."""
    result = copy(process)
    shared = {'model', 'encoded', 'keys', 'seeds', 'allowed_relations', 'token_offsets',
              'boundaries', 'supplied_mentions'}
    for name, value in vars(process).items():
        if name not in shared:
            setattr(result, name, _frozen(value))
    return result


def forced_call(process, prepared, *, last):
    """Run the production call, choosing only *when* to invoke its existing finish."""
    births = [replace(birth, newborn_count=0 if last else decision.openings, last=last, cap_terminal=False)
              for birth, decision in zip(prepared.births, prepared.decisions, strict=True)]
    forced = replace(prepared, births=births)
    return process.refine(process.apply_openings(forced), forced)


@dataclass(frozen=True)
class StopLabel:
    stop: bool
    finish: frozenset[int]
    continue_finish: frozenset[int]
    lost: frozenset[int]
    added: frozenset[int]
    successor_values: tuple = ()
    successor_supplied: tuple = ()
    false_added: frozenset = frozenset()
    false_removed: frozenset = frozenset()


def stop_label(*, finish, continued, facts, no_relation, fully_labelled):
    """Stopping is right exactly when one extra call adds no labelled identity."""
    if not fully_labelled:
        return None
    a = labelled_fact_ids(finish, facts, no_relation)
    b = labelled_fact_ids(continued, facts, no_relation)

    def wrong(values):
        return frozenset(tuple(slot) for slot in values
                         if slot[0] != no_relation and all(value >= 0 for value in slot)
                         and not any(fact.canonical.agrees(slot) for fact in facts))

    wrong_a, wrong_b = wrong(finish), wrong(continued)
    return StopLabel(not bool(b - a), a, b, a - b, b - a,
                     false_added=wrong_b - wrong_a, false_removed=wrong_a - wrong_b)


@torch.no_grad()
def paired_stop_labels(process, prepared, facts, fully_labelled):
    """Finish now versus one ordinary call then finish, from one frozen state.

    The forks clone the parked generators at the ends of their own rollouts.
    Both forks start from the same uniform stream and revision key for each
    eligible row. Ineligible peers never draw or advance a stream.
    Incomplete inventories and rows lacking two calls of machine room are unknown.
    The prepared call has already read document memory once; neither fork repeats
    that read before its first continuation.
    """
    eligible = [complete and not done and call + 2 <= process.max_calls
                for complete, done, call in zip(fully_labelled, process.done, process.calls, strict=True)]
    if not any(eligible):
        return [None] * process.rows
    finish = frozen_process(process)
    finish.done = [not flag for flag in eligible]
    forced_call(finish, prepared, last=True)
    left = [row[:count] for row, count in zip(finish.state.values.tolist(), finish.counts, strict=True)]
    del finish
    continued = frozen_process(process)
    continued.done = [not flag for flag in eligible]
    forced_call(continued, prepared, last=False)
    successor = [tuple(tuple(slot) for slot in row[:count])
                 for row, count in zip(continued.state.values.tolist(), continued.counts, strict=True)]
    supplied = [tuple(tuple(slot) for slot in row[:count])
                for row, count in zip(continued.state.supplied.tolist(), continued.counts, strict=True)]
    forced_call(continued, continued.prepare_call(), last=True)
    right = continued.state.values.tolist()
    labels = []
    for row, use in enumerate(eligible):
        if not use:
            labels.append(None)
            continue
        label = stop_label(finish=left[row], continued=right[row][:continued.counts[row]], facts=facts[row],
                           no_relation=process.model.no_relation, fully_labelled=True)
        labels.append(replace(label, successor_values=successor[row], successor_supplied=supplied[row]))
    return labels


@torch.no_grad()
def clock_stop_targets(process, prepared, facts, draws, documents):
    pairs = paired_stop_labels(process, prepared, facts, [document.fully_labelled for document in documents])
    clocks = [None if pair is None else clock_label(
        held=pair.successor_values, supplied=pair.successor_supplied, facts=gold, lifetimes=draw.lifetimes,
        level=level, fully_labelled=document.fully_labelled)
        for pair, gold, draw, level, document in zip(pairs, facts, draws, process.levels, documents, strict=True)]
    return clocks, pairs


def clock_stop_loss(prepared, levels, clocks, stops):
    """Per-document fixed-target MSE of the level ratio and BCE of the last-call choice.

    The attached memory is shared with the count likelihood's recurrent replay;
    no second recurrent path or gradient through either continuation is created.
    """
    next_levels = prepared.next_levels
    logits = prepared.stop_logits
    clock_rows = [row for row, label in enumerate(clocks) if label is not None]
    stop_rows = [row for row, label in enumerate(stops) if label is not None]
    clock_loss = torch.zeros_like(next_levels)
    stop_loss = torch.zeros_like(logits)
    if clock_rows:
        current = next_levels.new_tensor([levels[row] for row in clock_rows])
        target = next_levels.new_tensor([clocks[row].level / levels[row] for row in clock_rows])
        index = next_levels.new_tensor(clock_rows, dtype=torch.long)
        clock_loss = clock_loss.index_copy(0, index, (next_levels[index] / current - target).square())
    if stop_rows:
        target = logits.new_tensor([stops[row].stop for row in stop_rows])
        index = logits.new_tensor(stop_rows, dtype=torch.long)
        losses = torch.nn.functional.binary_cross_entropy_with_logits(logits[index], target, reduction="none")
        stop_loss = stop_loss.index_copy(0, index, losses)
    return {'level_clock': clock_loss, 'trajectory_stop': stop_loss,
            'clock_labelled': len(clock_rows), 'stop_labelled': len(stop_rows)}
