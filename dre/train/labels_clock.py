"""Extra S1/S2 decoder adaptations: forward-equivalent progress and legal-answer return."""

from dataclasses import dataclass, replace
import math
from random import Random
from time import perf_counter

import torch

from dre.extract.readout import f1, step_summary
from dre.extract.reverse import random_key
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
    """Use the chosen continuation or the inventory mode for a finish row."""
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
    chosen: tuple[int, int, int]
    alternative: tuple[int, int, int]

    @property
    def advantage(self):
        return f1(*self.alternative) - f1(*self.chosen)


def action_label(document, ontology, project, chosen, alternative, siblings):
    """Score paired emitted answers using the same sibling draws and legal projector."""
    if document.trusted_facts is None:
        return None
    record = document.record
    gold = [(s, o, ontology.native_label(record['source'], r)) for s, o, r in document.trusted_facts]

    def scored(own):
        answer = project([own, *siblings]).result
        return tuple(step_summary(record, answer, ontology, gold)[0]['counts'])

    return ActionLabel(scored(chosen), scored(alternative))


@dataclass
class ActionProbe:
    """Compare the policy's action with a keyed alternative at one preselected call."""
    owner: int
    call: int
    chosen: object = None
    alternative: object = None
    reused_calls: int = 0

    def alternative_action(self, process, prepared, row):
        call = process.calls[row]
        birth = prepared.births[row]
        if (self.alternative is not None or call + 1 >= process.max_calls
                or not (call == self.call or call < self.call and birth.last)):
            return None
        chosen = -1 if birth.last else birth.newborn_count
        room = process.max_slots - process.counts[row]
        inventory_mode = int(prepared.count_law[row].argmax().item())
        may_finish = can_finish_now(process.counts[row], replace(prepared.decisions[row], openings=inventory_mode))
        logs = prepared.count_log_probabilities[row, :room + 1].detach().double()
        families = []
        if may_finish and chosen != -1:
            families.append(-1)
        if may_finish and chosen != 0 and bool(logs[0].isfinite()):
            families.append(0)
        if room:
            counts = torch.arange(1, room + 1, device=logs.device)
            # P(prefix=n) = sum_{k>=n} P(count=k)/k. Remove the chosen action
            # before normalization so tiny but supported alternatives survive.
            prefix = (logs[1:] - counts.double().log()).flip(0).logcumsumexp(0).flip(0)
            prefix = prefix.masked_fill(counts == chosen, -torch.inf)
            if bool(prefix.isfinite().any()):
                families.append(1)
        if not families:
            return None
        rng = Random(random_key(process.seeds[row], 'alternative action', call))
        family = rng.choice(families)
        if family != 1:
            return family
        return rng.choices(range(1, room + 1), weights=prefix.softmax(0).tolist())[0]

    @torch.no_grad()
    def begin(self, process, prepared, alternative):
        """Run the alternate suffix on an isolated copy of the pre-call row."""
        self.call = process.calls[0]
        self.chosen_action = -1 if prepared.births[0].last else prepared.births[0].newborn_count
        self.alternative_openings = alternative
        self.history = [replace(record, target=None) for record in process.count_history[0]]
        self.history.append(CountRecord.capture(prepared.count_inputs[0], None))
        self.scalars = prepared.decision_scalars.detach()
        self.law = prepared.count_law.detach()
        began = perf_counter()
        openings = max(0, alternative)
        next_level = process.model.level_clock(prepared.document_memory, process.levels,
                                               prepared.decision_scalars, [process.max_calls - self.call], [openings])
        decision = replace(prepared.decisions[0], openings=openings, next_level=float(next_level[0]))
        birth = slot_birth_plan(existing_slots=process.counts[0], decision=decision, last=alternative == -1,
                               at_call_cap=False)
        self.alternative = finish_suffix(process, replace(prepared, decisions=[decision], births=[birth],
                                                          next_levels=next_level))
        self.alternative_exit = process.exits[0]
        self.alternative_seconds = perf_counter() - began

    def complete(self, process, prepared):
        began = perf_counter()
        self.chosen = finish_suffix(process, prepared)
        self.chosen_exit = process.exits[0]
        self.chosen_seconds = perf_counter() - began

    def loss(self, model, label):
        # Replay the recurrent memory. The legal count law and reward are fixed observations.
        memory, _, _ = model.count.replay([self.history])
        scores = model.actions(memory, self.scalars, self.law)[0]
        finish = scores.new_zeros(())
        chosen = finish if self.chosen_action == -1 else scores[self.chosen_action]
        alternate = finish if self.alternative_openings == -1 else scores[self.alternative_openings]
        return (alternate - chosen - label.advantage).square()

    def report(self, label):
        return dict(call=self.call + 1, chosen_action=self.chosen_action,
                    alternative_action=self.alternative_openings, chosen_counts=label.chosen,
                    alternative_counts=label.alternative, advantage=label.advantage,
                    chosen_exit=self.chosen_exit, alternative_exit=self.alternative_exit,
                    chosen_cap_terminal=self.chosen.births.cap_terminal,
                    alternative_cap_terminal=self.alternative.births.cap_terminal,
                    chosen_suffix_calls=self.chosen.call - self.call,
                    alternative_suffix_calls=self.alternative.call - self.call,
                    seconds=self.chosen_seconds + self.alternative_seconds,
                    reused_ordinary_calls=self.reused_calls)
