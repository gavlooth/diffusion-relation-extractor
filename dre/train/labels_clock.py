"""Extra S1/S2 decoder adaptations: forward-equivalent progress and legal-answer return."""

from dataclasses import dataclass, replace
import math
from random import Random
from time import perf_counter

import torch

from dre.extract.readout import f1, step_summary
from dre.head.rules import slot_birth_plan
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


def ordinary_call(process, prepared):
    """Advance with the legal count mode, even if the stop readout chose to finish."""
    return replace(prepared, births=[slot_birth_plan(existing_slots=count, decision=decision, last=False,
                                                      at_call_cap=False)
                                      for count, decision in zip(process.counts, prepared.decisions, strict=True)])


@torch.no_grad()
def run_call(process, prepared):
    process.apply_openings(prepared)
    return process.refine(process.content_frame(), prepared)


def _terminal_step(step):
    # Legal projection uses only the draw and circuit score.
    step.frame, step.condition, step.keep = None, [], None
    return step


@torch.no_grad()
def finish_suffix(process, prepared):
    """Complete one detached trajectory under the policy."""
    while True:
        step, = run_call(process, prepared)
        if process.done[0]:
            return _terminal_step(step)
        del step
        prepared = process.prepare_call()


@dataclass(frozen=True)
class ActionLabel:
    finish_now: tuple[int, int, int]
    continue_at_mode: tuple[int, int, int]
    continue_again: tuple[int, int, int] | None = None

    @property
    def advantage(self):
        return f1(*self.continue_at_mode) - f1(*self.finish_now)

    @property
    def next_advantage(self):
        if self.continue_again is not None:
            return f1(*self.continue_again) - f1(*self.continue_at_mode)


def action_label(document, ontology, project, finish_now, continue_at_mode, siblings, continue_again=None):
    """Score paired emitted answers using the same sibling draws and legal projector."""
    if document.trusted_facts is None:
        return None
    record = document.record
    gold = [(s, o, ontology.native_label(record['source'], r)) for s, o, r in document.trusted_facts]

    def scored(own):
        answer = project([own, *siblings]).result
        return tuple(step_summary(record, answer, ontology, gold)[0]['counts'])

    return ActionLabel(scored(finish_now), scored(continue_at_mode),
                       None if continue_again is None else scored(continue_again))


@dataclass
class ActionProbe:
    """Keep a uniform sample of reached calls where both stop and continue are legal."""
    owner: int
    lottery: Random
    eligible_calls: int = 0
    selected: object = None
    continue_again: object = None

    def select(self, process, row):
        if not process.counts[row] or process.calls[row] + 1 >= process.max_calls:
            return False
        self.eligible_calls += 1
        return self.lottery.randrange(self.eligible_calls) == 0

    @torch.no_grad()
    def complete(self, stop, continuation, terminal_birth, copy_row):
        began = perf_counter()
        prepared = stop.prepare_call()
        self.call = stop.calls[0]
        self.slots = stop.counts[0]
        self.history = [
            *stop.stop_history[0],
            (prepared.document_memory.detach(), prepared.decision_scalars.detach(), prepared.next_levels.detach()),
        ]
        self.reused_calls = continuation.calls[0] - self.call
        self.continuation_openings = prepared.decisions[0].openings
        stop.stop_history = None
        birth = slot_birth_plan(existing_slots=self.slots, decision=prepared.decisions[0],
                               last=True, at_call_cap=False)
        self.finish_now = finish_suffix(stop, replace(prepared, births=[birth]))
        if self.reused_calls:
            continuation_prepared = replace(continuation.prepare_call(), births=[terminal_birth])
        else:
            # The sampled decision was the natural stop. Branch from its exact prepass.
            continuation_prepared = ordinary_call(continuation, prepared)
            # H192 supervises the successor of the first populated stop. Never
            # recurse on the new branch or override a forced final call.
            if self.call == 1 and continuation.calls[0] + 2 < continuation.max_calls:
                run_call(continuation, continuation_prepared)
                continuation_prepared = continuation.prepare_call()
                if continuation_prepared.births[0].last:
                    branch = copy_row(continuation, 0)
                    branch.stop_history = None
                    self.next_inputs = (continuation_prepared.document_memory.detach(),
                                        continuation_prepared.decision_scalars.detach(),
                                        continuation_prepared.next_levels.detach())
                    started = perf_counter()
                    self.continue_again = finish_suffix(branch, ordinary_call(branch, continuation_prepared))
                    self.extra_seconds = perf_counter() - started
                    self.extra_exit = branch.exits[0]
        continuation.stop_history = None
        self.continue_at_mode = finish_suffix(continuation, continuation_prepared)
        self.continuation_exit = continuation.exits[0]
        self.seconds = perf_counter() - began

    def loss(self, model, label):
        state = None
        for memory, scalars, next_level in self.history:
            advantage, state = model.actions(memory, scalars, next_level, state)
        self.predicted_advantage = advantage[0].detach()
        error = (advantage[0] - label.advantage).square()
        if label.next_advantage is None:
            return error
        next_advantage, _ = model.actions(*self.next_inputs, state)
        self.next_prediction = next_advantage[0].detach()
        # Both decisions share one sampled document's weight, including ties.
        return torch.stack((error, (next_advantage[0] - label.next_advantage).square())).mean()

    def report(self, label):
        successor = None
        if label.next_advantage is not None:
            successor = dict(call=self.call + 2, predicted_advantage=float(self.next_prediction),
                             advantage=label.next_advantage, continuation_counts=label.continue_again,
                             finish_now_counts=label.continue_at_mode, exit=self.extra_exit,
                             terminal_call=self.continue_again.call, seconds=self.extra_seconds)
        return dict(call=self.call + 1, eligible_calls=self.eligible_calls, existing_slots=self.slots,
                    next_stop=successor,
                    stopped=self.reused_calls == 0, predicted_advantage=float(self.predicted_advantage),
                    continuation_openings=self.continuation_openings, finish_now_counts=label.finish_now,
                    continuation_counts=label.continue_at_mode, advantage=label.advantage,
                    continuation_exit=self.continuation_exit, reused_calls=self.reused_calls,
                    continuation_cap_terminal=self.continue_at_mode.births.cap_terminal,
                    continuation_suffix_calls=self.continue_at_mode.call - self.call, seconds=self.seconds)
