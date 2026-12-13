"""Extra S1/S2 decoder adaptation for forward-equivalent progress."""

from dataclasses import dataclass
import math

import torch

from dre.train.targets import placed_facts


_ALL_FIELDS = (True,) * 5


def _eligible_curve(lifetimes, eligible):
    if eligible is None:
        eligible = [_ALL_FIELDS] * len(lifetimes)
    terms = []
    for lifetime, (rel, ss, se, os, oe) in zip(lifetimes, eligible, strict=True):
        # For a surviving fact the sorted reveal pair hides start with u² and end
        # with 2u-u². Their sum is 2u; never decouple which alias a role resolves.
        linear = rel + 2 * (se + oe)
        quadratic = ss + os - se - oe
        if linear + quadratic:
            terms.append((lifetime, linear, quadratic))
    return terms


def unresolved_curve(level, lifetimes, eligible=None):
    """Mean forward-unresolved share over unsupplied sides, including deleted facts."""
    terms = _eligible_curve(lifetimes, eligible)
    if not terms:
        return None
    total, hidden = 0, 0.
    for lifetime, linear, quadratic in terms:
        total += linear + quadratic
        u = 1. if lifetime <= level else level / lifetime
        hidden += u * (linear + u * quadratic)
    return hidden / total


def inverse_unresolved_curve(share, lifetimes, eligible=None):
    """Invert the keyed forward curve on the segment between consecutive lifetimes."""
    terms = sorted(_eligible_curve(lifetimes, eligible))
    if not terms:
        return None
    if not 0 <= share <= 1:
        raise ValueError('unresolved share must be in [0,1]')
    target = share * sum(a + b for _, a, b in terms)
    if share == 1:
        return terms[-1][0]
    saturated = sum(a + b for t, a, b in terms if not t)
    if target <= saturated:
        return 0.
    linear = math.fsum(a / t for t, a, _ in terms if t)
    quadratic = math.fsum(b / t**2 for t, _, b in terms if t)
    for t, a, b in terms:
        if not t:
            continue
        residual = target - saturated
        if residual <= t * (linear + t * quadratic):
            # The positive root, written without subtracting nearly equal numbers.
            return 2 * residual / (linear + math.sqrt(max(0., linear**2 + 4 * quadratic * residual)))
        saturated += a + b
        linear -= a / t
        quadratic -= b / t**2
    return terms[-1][0]


def interior_level(level, target):
    """Project a label into the representable open interval (0, current level)."""
    return min(math.nextafter(level, 0.), max(math.nextafter(0., level), target))


@dataclass(frozen=True)
class ClockLabel:
    level: float
    unresolved: int
    eligible: int


def clock_label(*, held, supplied, facts, lifetimes, level, fully_labelled):
    """Unresolved labelled fields in an ordinary successor, placing each fact at most once."""
    if not fully_labelled:
        return None
    values = [[None if value is None or value < 0 else value for value in slot] for slot in held]
    fixed = [[value if flag else None for value, flag in zip(slot, flags, strict=True)]
             for slot, flags in zip(values, supplied, strict=True)]
    placement = placed_facts(values, facts, supplied=fixed)
    owners = {fact: slot for slot, fact in enumerate(placement) if fact is not None}
    unresolved, eligible, masks = 0, 0, []
    for index, fact in enumerate(facts):
        if index not in owners:
            masks.append(_ALL_FIELDS)
            unresolved += 5
            eligible += 5
            continue
        slot = owners[index]
        shown, flags = values[slot], supplied[slot]
        mask = tuple(not flag for flag in flags)
        weight = sum(mask)
        masks.append(mask)
        eligible += weight
        canonical = fact.canonical
        right = int(mask[0] and shown[0] == canonical.label)
        for members, aliases in (((1, 2), canonical.subjects), ((3, 4), canonical.objects)):
            right += max(sum(mask[f] and shown[f] == value for f, value in zip(members, alias))
                         for alias in aliases
                         if all(mask[f] or shown[f] == value for f, value in zip(members, alias)))
        unresolved += weight - right
    if not eligible:
        return None
    target = inverse_unresolved_curve(unresolved / eligible, lifetimes, masks)
    return ClockLabel(interior_level(level, target), unresolved, eligible)


def clock_loss(next_levels, levels, labels):
    rows = [row for row, label in enumerate(labels) if label is not None]
    loss = torch.zeros_like(next_levels)
    if rows:
        current = next_levels.new_tensor([levels[row] for row in rows])
        target = next_levels.new_tensor([labels[row].level / levels[row] for row in rows])
        index = next_levels.new_tensor(rows, dtype=torch.long)
        loss = loss.index_copy(0, index, (next_levels[index] / current - target).square())
    return loss
