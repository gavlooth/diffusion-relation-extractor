"""Extra S1/S2 decoder adaptations: forward-equivalent progress and legal-answer return."""

from copy import copy
from dataclasses import dataclass, replace
import math
from time import perf_counter

import torch

from dre.extract.readout import f1, step_summary
from dre.head.count import CountRecord
from dre.head.rules import can_finish_now, slot_birth_plan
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
    """Choose ordinary openings independently of the stop estimate (not a cap call)."""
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


def _can_compare_stop(process, prepared, row):
    return (process.calls[row] + 1 < process.max_calls
            and can_finish_now(process.counts[row], prepared.decisions[row]))


def finish_now(process, prepared):
    """Terminal counterfactual on one row, leaving its RNG and ordinary state untouched."""
    if not _can_compare_stop(process, prepared, 0):
        raise ValueError("the stop probe requires a natural stop and another available call")
    finished = copy(process)
    # apply_openings can revise in place in retry memory; the held/soft state itself
    # is replaced. Terminal refine has no keep decisions and never mutates keep memory.
    for name in ('retry_values', 'retry_fields', 'retry_accepted'):
        setattr(finished, name, getattr(process, name).clone())
    for name in ('calls', 'levels', 'done', 'exits', 'previous_actions'):
        setattr(finished, name, list(getattr(process, name)))
    finished.generators = [process.generators[0].clone_state()]
    if not prepared.births[0].last:
        finished_birth = slot_birth_plan(existing_slots=process.counts[0], decision=prepared.decisions[0],
                                         last=True, at_call_cap=False)
        prepared = replace(prepared, births=[finished_birth])
    return _terminal_step(run_call(finished, prepared)[0])


def _held(process, row):
    return process.state.values[row, :process.counts[row]].tolist()


class StopSuffix:
    """Activity has no reward; track it to make no-birth churn visible."""

    def __init__(self, first):
        self.newborns = self.retries = self.repeated = 0
        self.seen = {tuple(map(tuple, first))}

    def observe(self, process, row=0):
        newborns, _, retries = process.previous_actions[row]
        self.newborns += newborns
        self.retries += retries
        if not self.newborns and not process.done[row]:
            held = tuple(map(tuple, _held(process, row)))
            self.repeated += held in self.seen
            self.seen.add(held)
        elif newborns:
            self.seen.clear()


def finish_suffix(process, prepared, suffix=None, *, force_first=False):
    """Finish on-policy from here after forcing the first ordinary call if needed."""
    if force_first:
        prepared = ordinary_call(process, prepared)
    while True:
        last = prepared.births[0].last
        steps = run_call(process, prepared)
        if suffix is not None:
            suffix.observe(process)
        if last:
            return _terminal_step(steps[0])
        del steps
        prepared = process.prepare_call()


@dataclass(frozen=True)
class StopLabel:
    finish: tuple[int, int, int]
    continued: tuple[int, int, int]

    @property
    def advantage(self):
        return f1(*self.continued) - f1(*self.finish)


def stop_label(document, ontology, project, finish, continued, siblings):
    """Score the two emitted answers with the production pooled legal projector and evaluator."""
    if document.trusted_facts is None:
        return None
    record = document.record
    gold = [(s, o, ontology.native_label(record['source'], r)) for s, o, r in document.trusted_facts]

    def scored(own):
        answer = project([own, *siblings]).result
        return tuple(step_summary(record, answer, ontology, gold)[0]['counts'])

    return StopLabel(scored(finish), scored(continued))


@dataclass
class StopProbe:
    """One preselected own call, its paired returns and detached pre-call memory inputs."""
    owner: int
    call: int
    finish: object = None
    continued: object = None
    reused_calls: int = 0

    def should_begin(self, process, prepared, row):
        call = process.calls[row]
        selected = call == self.call
        earlier_stop = call < self.call and prepared.births[row].last
        return (self.finish is None and (selected or earlier_stop)
                and _can_compare_stop(process, prepared, row))

    def begin(self, process, prepared):
        self.started = perf_counter()
        self.finish = finish_now(process, prepared)
        self.call = process.calls[0]
        self.forced = prepared.births[0].last
        self.history = [replace(record, target=None) for record in process.count_history[0]]
        self.history.append(CountRecord.capture(prepared.count_inputs[0], None))
        self.scalars = prepared.decision_scalars
        self.suffix = StopSuffix(_held(process, 0))

    def complete(self, process, prepared):
        self.continued = finish_suffix(process, prepared, self.suffix,
                                       force_first=process.calls[0] == self.call and self.forced)
        self.exit = process.exits[0]
        self.seconds = perf_counter() - self.started

    def loss(self, model, label):
        # Replay only the recurrent memory, not the count readout or denoiser.
        memory, _, _ = model.count.replay([self.history])
        prediction = model.trajectory_stop(memory, self.scalars)[0]
        return (prediction - label.advantage).square()

    def report(self, label):
        return dict(call=self.call + 1, forced=self.forced, finish_counts=label.finish,
                    continued_counts=label.continued, advantage=label.advantage,
                    exit=self.exit, cap_terminal=self.continued.births.cap_terminal,
                    suffix_calls=self.continued.call - self.call,
                    seconds=self.seconds, reused_ordinary_calls=self.reused_calls,
                    newborns=self.suffix.newborns, accepted_retries=self.suffix.retries,
                    repeated_held_states=self.suffix.repeated if not self.suffix.newborns else None)
