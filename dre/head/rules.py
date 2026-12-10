"""The trained extractor's temporary hand-made decisions and exact circuit queries."""

from dataclasses import dataclass
import math

import torch

from dre.circuit.draws import sample
from dre.circuit.evidence import HIDDEN, Hidden, Points, Values, field_conjunction
from dre.circuit.queries import SlotQuery, condition_pass, proposal_event, slot_queries


@dataclass(frozen=True)
class OpeningDecision:
    expected_missing: float
    expected_f1: float
    tail_cut: int
    openings: int
    next_level: float


def next_noise_level(*, level: float, openings: int, expected_missing: float, n_hat: int) -> float:
    # Hand-made rule to be replaced later: halving or the larger count-derived step (R26).
    if openings > 0 and expected_missing > n_hat + 1:
        return max(level * (1 - openings / expected_missing), level / 2)
    return level / 2


def opening_decision(*, probabilities, n_hat: int, existing_slots: int, max_slots: int, level: float) -> OpeningDecision:
    # Hand-made rule to be replaced later: half-best-expected-F1 tail cut and plus-one cap (R25/R11).
    remaining = max_slots - existing_slots
    if not 0 <= n_hat <= existing_slots <= max_slots or len(probabilities) != remaining + 1:
        raise ValueError("count law and existing slots disagree")
    if not 0 < level <= 1:
        raise ValueError("diffusion level must be in (0,1]")
    if any(not math.isfinite(p) or p < 0 for p in probabilities) or abs(sum(probabilities) - 1) > 1e-12:
        raise ValueError("count law is not normalized")
    expected_missing = sum(m * p for m, p in enumerate(probabilities))
    expected_f1 = 0.
    for size in range(remaining + 1):
        expected = 0.
        for missing, probability in enumerate(probabilities):
            denominator = 2 * n_hat + size + missing
            expected += probability * (2 * (n_hat + min(size, missing)) / denominator if denominator else 1.)
        expected_f1 = max(expected_f1, expected)
    tail, tail_cut = 0., 0
    for missing in reversed(range(1, len(probabilities))):
        tail += probabilities[missing]
        tail_cut += tail > expected_f1 / 2
    openings = min(n_hat + 1, tail_cut) if expected_missing > n_hat + 1 else tail_cut
    return OpeningDecision(expected_missing, expected_f1, tail_cut, openings,
                           next_noise_level(level=level, openings=openings, expected_missing=expected_missing, n_hat=n_hat))


def stops(*, after_nothing_added: bool, openings: int, has_hidden: bool) -> bool:
    # Hand-made rule to be replaced later: an unproductive call is followed by the last call (H167).
    return after_nothing_added or (openings == 0 and not has_hidden)


def added_nothing(*, openings: int, committed_fields: int, accepted_revisions: int) -> bool:
    # Hand-made rule to be replaced later: reopening alone is not progress in the trained stop (H167).
    return openings == 0 and committed_fields == 0 and accepted_revisions == 0


@dataclass(frozen=True)
class SlotBirthPlan:
    first_newborn_id: int
    newborn_count: int
    next_level: float
    last: bool
    cap_terminal: bool


def slot_birth_plan(*, existing_slots: int, decision: OpeningDecision, last: bool, at_call_cap: bool) -> SlotBirthPlan:
    # Hand-made rule to be replaced later: natural last opens nothing; ceiling last opens the full cut.
    cap_terminal = at_call_cap and not last
    count = decision.tail_cut if cap_terminal else (0 if last else decision.openings)
    return SlotBirthPlan(existing_slots, count, decision.next_level, last or at_call_cap, cap_terminal)


@dataclass(frozen=True)
class HeldScope:
    slot: int
    fields: tuple[bool, ...]


def held_scopes(*, held, supplied, no_relation: int):
    """Subject pair, object pair, whole fact; only held unsupplied members, duplicates removed."""
    result = []
    for slot, (values, fixed) in enumerate(zip(held, supplied)):
        seen = set()
        for members in ((1, 2), (3, 4), (0, 1, 2, 3, 4)):
            if len(members) == 2 and (values[0] is None or values[0] == no_relation):
                continue
            fields = tuple(f in members and values[f] is not None and not fixed[f] for f in range(5))
            if any(fields) and fields not in seen:
                result.append(HeldScope(slot, fields))
                seen.add(fields)
    return result


def select_held_scope(*, scopes, log_probabilities, empty):
    # Hand-made rule to be replaced later: greatest per-meaningful-field surprise, ties by slot/action.
    best, largest = None, -math.inf
    for scope, log_p, is_empty in sorted(zip(scopes, log_probabilities, empty), key=lambda x: x[0].slot):
        if math.isnan(log_p) or log_p == math.inf:
            raise ValueError("invalid held-scope conditional probability")
        meaningful = 1 if is_empty else sum(scope.fields)
        surprise = -min(log_p, 0.) / meaningful
        if surprise > largest:
            largest, best = surprise, scope
    return best


def accepts_retry(*, old_log_probability: float, proposed_log_probability: float,
                  same_event: bool, log_normaliser: float, slots: int, selected: bool = True) -> bool:
    # Hand-made rule to be replaced later: strict joint improvement above FP32 partition resolution (H163).
    scale = max([abs(log_normaliser)] + [abs(log_normaliser + p) for p in (old_log_probability, proposed_log_probability) if math.isfinite(p)])
    resolution = torch.finfo(torch.float32).eps * (1 + scale) * (1 + slots * 5)
    return (selected and not same_event and math.isfinite(proposed_log_probability)
            and (old_log_probability == -math.inf or proposed_log_probability - old_log_probability > resolution))


def reopened_fields(*, logits, reopenable, last: bool):
    # Hand-made rule to be replaced later: H172 reopens positive held-unsupplied outputs, never on last.
    return [not last and bool(held) and logit > 0 for logit, held in zip(logits, reopenable)]


@torch.no_grad()
def held_scope_log_probabilities(call, evidence, scopes):
    """Each held event's conditional log p with just its scope released; other slots stay pinned."""
    pinned = condition_pass(call, evidence)
    result = []
    for document, events in enumerate(scopes):
        queries = []
        for scope in events:
            fields = evidence[document].fields[scope.slot]
            released = [HIDDEN if free else value for free, value in zip(scope.fields, fields)]
            queries.append(SlotQuery(scope.slot, released, list(fields)))
        # Held fields' soft factors stay disabled in the original condition, just as
        # Rust's replaced_inputs keeps the pinned pass's leaf banks.
        released = slot_queries(pinned, document, queries, [])
        log_z = float(pinned.forward.log_evidence[document])
        result.append([min(log_z - den, 0.) for den in released.log_evidence])
    return result


@torch.no_grad()
def joint_log_probabilities(pass_, alternatives):
    """Joint event alternatives `[alternative][document][(slot, five field events)]`."""
    result = []
    for alternative in alternatives:
        evidence = [own.copy() for own in pass_.condition]
        for own, events in zip(evidence, alternative):
            for slot, fields in events:
                own.fields[slot] = [field_conjunction(old, new) for old, new in zip(own.fields[slot], fields)]
        joint = condition_pass(pass_.call, pass_.condition, evidence)
        result.append(joint.forward.log_evidence - pass_.forward.log_evidence)
    return torch.stack(result)


@dataclass
class RetryResult:
    selected: list
    samples: list
    old_log_probabilities: torch.Tensor
    proposed_log_probabilities: torch.Tensor
    accepted: list[bool]
    evidence: list


@torch.no_grad()
def retry_held_values(call, evidence, scopes, uniforms):
    """Select per document, draw from the released circuit, compare two canonical joint events.

    Callers build canonical endpoint evidence using `Points` containing every byte alias;
    supplied fields never appear in `scopes`. The returned evidence changes only accepted
    scope members, retaining every unrelated held field and every supplied constraint.
    """
    scores = held_scope_log_probabilities(call, evidence, scopes)
    selected = []
    reduced = [own.copy() for own in evidence]
    for d, (events, logs) in enumerate(zip(scopes, scores)):
        empty = [isinstance(evidence[d].fields[s.slot][0], Values)
                 and evidence[d].fields[s.slot][0].values == (call.no_relation,) for s in events]
        chosen = select_held_scope(scopes=events, log_probabilities=logs, empty=empty)
        selected.append(chosen)
        if chosen is not None:
            reduced[d].fields[chosen.slot] = [HIDDEN if free else old for free, old in zip(chosen.fields, reduced[d].fields[chosen.slot])]
    pass_ = condition_pass(call, reduced)
    samples = sample(pass_, uniforms)
    old_events, proposed_events = [], []
    for d, chosen in enumerate(selected):
        old, proposed = [], []
        if chosen is not None:
            old_empty = isinstance(evidence[d].fields[chosen.slot][0], Values) and evidence[d].fields[chosen.slot][0].values == (call.no_relation,)
            new_empty = samples[d].facts[chosen.slot][0] == call.no_relation
            old_fields, new_fields = [HIDDEN] * 5, [HIDDEN] * 5
            for f, free in enumerate(chosen.fields):
                if free and (f == 0 or not old_empty):
                    old_fields[f] = evidence[d].fields[chosen.slot][f]
                    if f == 0 or not new_empty:
                        new_fields[f] = proposal_event(pass_, d, chosen.slot, f, samples[d])
            old, proposed = [(chosen.slot, old_fields)], [(chosen.slot, new_fields)]
        old_events.append(old)
        proposed_events.append(proposed)
    old_p, new_p = joint_log_probabilities(pass_, [old_events, proposed_events])
    accepted = [accepts_retry(old_log_probability=float(old_p[d]), proposed_log_probability=float(new_p[d]),
                              same_event=old_events[d] == proposed_events[d], log_normaliser=float(pass_.forward.log_evidence[d]),
                              slots=call.counts[d], selected=chosen is not None) for d, chosen in enumerate(selected)]
    updated = [own.copy() for own in evidence]
    for d, chosen in enumerate(selected):
        if accepted[d]:
            # Canonical EMPTY has no active endpoints; an EMPTY -> positive retry does not
            # immediately pin endpoints that had only been inactive markers before the retry.
            for f, free in enumerate(chosen.fields):
                if free:
                    updated[d].fields[chosen.slot][f] = proposed_events[d][0][1][f]
    return RetryResult(selected, samples, old_p, new_p, accepted, updated)
