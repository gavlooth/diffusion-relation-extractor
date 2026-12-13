"""The trained extractor's temporary hand-made decisions and exact circuit queries."""

from dataclasses import dataclass, replace
import math

import torch

from dre.circuit.draws import sample
from dre.circuit.evidence import FIELDS, HIDDEN, Values
from dre.circuit.queries import ProposalSource, SlotQuery, condition_pass, slot_queries


@dataclass(frozen=True)
class OpeningDecision:
    expected_missing: float
    openings: int
    next_level: float


# Nine calls center the requested eight-to-ten computation budget.
REFINEMENT_CALLS = 9


def refinement_call_limit(max_calls):
    if type(max_calls) is not int or max_calls < 1:
        raise ValueError("max_calls must be a positive integer")
    return min(REFINEMENT_CALLS, max_calls)



@dataclass(frozen=True)
class SlotBirthPlan:
    first_newborn_id: int
    newborn_count: int
    next_level: float
    last: bool
    cap_terminal: bool


def slot_birth_plan(*, existing_slots: int, decision: OpeningDecision, call: int, max_calls: int) -> SlotBirthPlan:
    # Final openings receive their circuit draw before completion.
    empty = existing_slots == 0 and decision.openings == 0
    limited = call >= max_calls and call < REFINEMENT_CALLS and not empty
    return SlotBirthPlan(existing_slots, decision.openings, decision.next_level,
                         empty or limited or call >= REFINEMENT_CALLS, limited)


@dataclass(frozen=True)
class HeldScope:
    slot: int
    fields: tuple[bool, ...]


def partition_resolution(scale, slots):
    return torch.finfo(torch.float32).eps * (1 + scale) * (1 + slots * FIELDS)


def conditional_log_probability(log_event, log_condition, slots, *, require_mass=False):
    """Clip roundoff only; NaN marks a corrupt score for the caller's host readback."""
    event, condition = log_event.double(), log_condition.double()
    ratio = event - condition
    invalid = ~condition.isfinite() | event.isnan() | event.isposinf() | (require_mass & event.isneginf())
    resolution = partition_resolution(torch.maximum(event.abs(), condition.abs()), slots)
    return ratio.clamp_max(0).masked_fill(invalid | (ratio > resolution), torch.nan)


def accepts_retry(*, old_log_probability: float, proposed_log_probability: float,
                  same_event: bool, log_normaliser: float, slots: int, selected: bool = True) -> bool:
    # H163: strict joint improvement above FP32 partition resolution.
    scale = max([abs(log_normaliser)] + [abs(log_normaliser + p) for p in (old_log_probability, proposed_log_probability) if math.isfinite(p)])
    resolution = partition_resolution(scale, slots)
    return (selected and not same_event and math.isfinite(proposed_log_probability)
            and (old_log_probability == -math.inf or proposed_log_probability - old_log_probability > resolution))


def sample_listed(pass_, streams):
    """Keep row indices without sampling any document whose stream is absent."""
    if any(stream is None for stream in streams):
        counts = [0 if stream is None else count for stream, count in zip(streams, pass_.call.counts, strict=True)]
        pass_ = replace(pass_, call=replace(pass_.call, counts=counts))
        # A zero-slot document never reads its padding uniform.
        streams = [[0.] if stream is None else stream for stream in streams]
    return sample(pass_, streams)


@dataclass(frozen=True)
class RetryResult:
    scope: HeldScope
    proposed: list[int]
    returned: tuple[bool, ...]
    old_log_probability: float
    proposed_log_probability: float
    accepted: bool


@torch.no_grad()
def retry_held_values(call, evidence, selected, uniforms, source=None):
    """Compare one old/new canonical event per document under its one released condition."""
    reduced, active = list(evidence), []
    for row, scope in enumerate(selected):
        if scope is not None:
            own = evidence[row].copy()
            own.fields[scope.slot] = [HIDDEN if free else old
                                      for free, old in zip(scope.fields, own.fields[scope.slot], strict=True)]
            reduced[row] = own
            active.append(row)
    if not active:
        return [None] * call.documents
    pass_ = condition_pass(call, reduced)
    samples = sample_listed(pass_, uniforms)
    if source is None:
        source = ProposalSource(None if call.canonical_alias is None else call.canonical_alias.cpu())
    values = source.draws(samples, call.slots, call.no_relation).tolist()
    queries, replacements = [[] for _ in selected], []
    for row in active:
        scope = selected[row]
        slot = scope.slot
        old_fields = evidence[row].fields[slot]
        condition = reduced[row].fields[slot]
        old_empty = old_fields[0] == Values((call.no_relation,))
        new_empty = samples[row].facts[slot][0] == call.no_relation
        returned = tuple(free and (f == 0 or not (old_empty or new_empty)) for f, free in enumerate(scope.fields))
        proposed = source.events(row, values[row][slot], samples[row].endpoints[slot],
                                 call.classes(1), new_empty, returned)
        old = [HIDDEN if free and f != 0 and old_empty else field
               for f, (free, field) in enumerate(zip(scope.fields, old_fields, strict=True))]
        new = [base if event is None else event for base, event in zip(condition, proposed, strict=True)]
        queries[row] = [SlotQuery(slot, old, condition), SlotQuery(slot, new, condition)]
        replacements.append((returned, old == new))
    answers = slot_queries(pass_, queries)
    owners = torch.tensor(active, device=answers.log_condition.device)
    normalizers = answers.log_condition[owners].double()
    events = answers.log_evidence.double().view(-1, 2)
    ratios = events - normalizers[:, None]
    # Keep the original gain even for a tiny rounding excursion over log(1).
    scale = torch.maximum(events.abs(), normalizers[:, None].abs())
    counts = owners.new_tensor(call.counts)[owners, None]
    ratios.masked_fill_(ratios > partition_resolution(scale, counts), torch.nan)
    scores = torch.column_stack((normalizers, ratios)).tolist()
    result = [None] * call.documents
    for row, (normalizer, old, new), (returned, same) in zip(active, scores, replacements, strict=True):
        if not math.isfinite(normalizer) or any(math.isnan(log) or log == math.inf for log in (old, new)):
            raise ValueError(f"invalid joint revision score for document {row}")
        scope = selected[row]
        accepted = accepts_retry(old_log_probability=old, proposed_log_probability=new, same_event=same,
                                 log_normaliser=normalizer, slots=call.counts[row])
        result[row] = RetryResult(scope, values[row][scope.slot], returned, old, new, accepted)
    return result


class RetryCounts:
    """Evaluator-only counts; observing an attempt never changes its outcome."""

    def __init__(self):
        self.report = dict(attempted_groups=0, accepted_groups=0)

    def __call__(self, results):
        for result in results:
            if result is not None:
                self.report["attempted_groups"] += 1
                self.report["accepted_groups"] += int(result.accepted)
