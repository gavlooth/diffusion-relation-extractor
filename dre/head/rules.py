"""The trained extractor's temporary hand-made decisions and exact circuit queries."""

from dataclasses import dataclass
import math

import torch

from dre.circuit.draws import sample
from dre.circuit.evidence import HIDDEN, Values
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


def accepts_retry(*, old_log_probability: float, proposed_log_probability: float,
                  same_event: bool, log_normaliser: float, slots: int, selected: bool = True) -> bool:
    # Hand-made rule to be replaced later: strict joint improvement above FP32 partition resolution (H163).
    scale = max([abs(log_normaliser)] + [abs(log_normaliser + p) for p in (old_log_probability, proposed_log_probability) if math.isfinite(p)])
    resolution = torch.finfo(torch.float32).eps * (1 + scale) * (1 + slots * 5)
    return (selected and not same_event and math.isfinite(proposed_log_probability)
            and (old_log_probability == -math.inf or proposed_log_probability - old_log_probability > resolution))


@dataclass
class RetryResult:
    selected: list
    samples: list
    old_log_probabilities: list
    proposed_log_probabilities: list
    accepted: list[list[bool]]
    evidence: list


@torch.no_grad()
def retry_held_values(call, evidence, selected, uniforms):
    """Draw all selected slot groups together; compare each canonical event under that law.

    Every slot chooses before the draw. Each comparison uses the same released
    condition and normalizer for its old and proposed values. Supplied fields
    never appear in a selected group. Acceptance remains a hand-made rule.
    """
    reduced = [own.copy() for own in evidence]
    for own, choices in zip(reduced, selected, strict=True):
        for chosen in choices:
            own.fields[chosen.slot] = [HIDDEN if free else old for free, old in zip(chosen.fields, own.fields[chosen.slot])]
    pass_ = condition_pass(call, reduced)
    samples = sample(pass_, uniforms)
    updated = [own.copy() for own in evidence]
    old_p, new_p, accepted = [], [], []
    for d, choices in enumerate(selected):
        queries, events = [], []
        for chosen in choices:
            old_empty = isinstance(evidence[d].fields[chosen.slot][0], Values) and evidence[d].fields[chosen.slot][0].values == (call.no_relation,)
            new_empty = samples[d].facts[chosen.slot][0] == call.no_relation
            old_fields, new_fields = list(reduced[d].fields[chosen.slot]), list(reduced[d].fields[chosen.slot])
            for f, free in enumerate(chosen.fields):
                if free:
                    old_fields[f] = evidence[d].fields[chosen.slot][f] if f == 0 or not old_empty else HIDDEN
                    new_fields[f] = proposal_event(pass_, d, chosen.slot, f, samples[d]) if f == 0 or not new_empty else HIDDEN
            queries.extend((SlotQuery(chosen.slot, old_fields, reduced[d].fields[chosen.slot]),
                            SlotQuery(chosen.slot, new_fields, reduced[d].fields[chosen.slot])))
            events.append((old_fields, new_fields))
        logs = slot_queries(pass_, d, queries, []).log_evidence if queries else []
        normalizer = float(pass_.forward.log_evidence[d])
        before = [min(value - normalizer, 0.) for value in logs[::2]]
        after = [min(value - normalizer, 0.) for value in logs[1::2]]
        decisions = []
        for chosen, old, new, (old_fields, new_fields) in zip(choices, before, after, events, strict=True):
            decision = accepts_retry(old_log_probability=old, proposed_log_probability=new,
                                     same_event=old_fields == new_fields, log_normaliser=normalizer,
                                     slots=call.counts[d])
            decisions.append(decision)
            if decision:
                for f, free in enumerate(chosen.fields):
                    if free:
                        updated[d].fields[chosen.slot][f] = new_fields[f]
        old_p.append(before)
        new_p.append(after)
        accepted.append(decisions)
    return RetryResult(selected, samples, old_p, new_p, accepted, updated)


class RetryInteractions:
    """Evaluator-only exact joint queries; observing an attempt never changes its outcome."""

    def __init__(self):
        self.report = dict(attempted_groups=0, accepted_groups=0, multi_accepted_document_calls=0,
                           union_below_product=0, union_gain_below_sum=0,
                           finite_union_gains=0, nonfinite_union_gains=0,
                           joint_log_gain_sum=0., individual_log_gain_sum=0.)

    @torch.no_grad()
    def __call__(self, call, evidence, result):
        self.report["attempted_groups"] += sum(map(len, result.selected))
        self.report["accepted_groups"] += sum(sum(row) for row in result.accepted)
        multi = [d for d, decisions in enumerate(result.accepted) if sum(decisions) > 1]
        self.report["multi_accepted_document_calls"] += len(multi)
        if not multi:
            return
        reduced = [own.copy() for own in evidence]
        for own, choices in zip(reduced, result.selected, strict=True):
            for choice in choices:
                own.fields[choice.slot] = [HIDDEN if free else value for free, value in zip(choice.fields, own.fields[choice.slot])]
        old, new = [own.copy() for own in reduced], [own.copy() for own in reduced]
        for d in multi:
            for choice, accepted in zip(result.selected[d], result.accepted[d], strict=True):
                if not accepted:
                    continue
                is_empty = isinstance(evidence[d].fields[choice.slot][0], Values) and evidence[d].fields[choice.slot][0].values == (call.no_relation,)
                for field, free in enumerate(choice.fields):
                    if free:
                        old[d].fields[choice.slot][field] = evidence[d].fields[choice.slot][field] if field == 0 or not is_empty else HIDDEN
                        new[d].fields[choice.slot][field] = result.evidence[d].fields[choice.slot][field]
        base = condition_pass(call, reduced).forward.log_evidence
        before = condition_pass(call, reduced, old).forward.log_evidence - base
        after = condition_pass(call, reduced, new).forward.log_evidence - base
        for d in multi:
            old_log, new_log = float(before[d]), float(after[d])
            own = [(a, b) for a, b, yes in zip(result.old_log_probabilities[d], result.proposed_log_probabilities[d],
                                              result.accepted[d], strict=True) if yes]
            old_sum, new_sum = sum(a for a, _ in own), sum(b for _, b in own)
            scale = max([abs(float(base[d]))] + [abs(float(base[d]) + value) for value in (old_log, new_log) if math.isfinite(value)])
            resolution = torch.finfo(torch.float32).eps * (1 + scale) * (1 + call.counts[d] * 5)
            self.report["union_below_product"] += int(new_log < new_sum - resolution)
            joint_gain, individual_gain = new_log - old_log, new_sum - old_sum
            if math.isfinite(joint_gain) and math.isfinite(individual_gain):
                self.report["finite_union_gains"] += 1
                self.report["union_gain_below_sum"] += int(joint_gain < individual_gain - resolution)
                self.report["joint_log_gain_sum"] += joint_gain
                self.report["individual_log_gain_sum"] += individual_gain
            else:
                self.report["nonfinite_union_gains"] += 1
