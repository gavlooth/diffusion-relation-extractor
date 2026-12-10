"""The circuit's log evidence and event likelihood equal exact enumeration, in 64-bit."""

import math

import pytest
import torch

from dre.circuit.evidence import ChainEvidence, Point, Points, TupleSet, Values
from dre.circuit.oracle import Toy

TOLERANCE = 1e-10


def conditions(toy: Toy) -> dict[str, ChainEvidence]:
    """Evidence of every kind the call handles, on a two-slot toy (relations 0 EMPTY, 1, 2)."""
    none, inactive = toy.tokens - 1, toy.tokens
    a, b, c = Point(0, 0), Point(1, 0), Point(1, 1)
    out = {"hidden": ChainEvidence.hidden(2)}
    revealed = ChainEvidence.hidden(2)
    revealed.fields[0][0] = Values((1,))
    revealed.fields[0][1] = Points((a, c))
    revealed.fields[0][2] = Values((1, none))
    revealed.fields[1][3] = Values((0, inactive))
    out["revealed"] = revealed
    empty = ChainEvidence.hidden(2)
    empty.fields[1] = [Values((0,)), Values((inactive,)), Values((inactive,)), Values((inactive,)), Values((inactive,))]
    out["empty"] = empty
    supplied = ChainEvidence.hidden(2)
    supplied.supplied_endpoint_mentions = ((a, b), (b, c), (c, Point(none, 0)))
    out["supplied"] = supplied
    negative = ChainEvidence.hidden(2)
    negative.absent = [TupleSet((1,), ((a, b), (b, c)), ((b, c),)), TupleSet((1, 2), ((a, b),), ((a, a), (b, c)))]
    out["negative"] = negative
    negative_fixed = negative.copy()
    negative_fixed.fields[0][2] = Points((b,))
    negative_fixed.fields[0][4] = Points((c,))
    out["negative fixed ends"] = negative_fixed
    combined = supplied.copy()
    combined.absent = list(negative.absent)
    combined.slot_absent = [[], [TupleSet((2,), ((b, c),), ((c, Point(none, 0)),))]]
    out["supplied and negative"] = combined
    pairs = ChainEvidence.hidden(2)
    pairs.set_slot_endpoint_pairs(1, 0, [(a, b), (c, c)])
    pairs.set_slot_endpoint_pairs(1, 1, [(b, b)])
    out["slot pairs"] = pairs
    return out


@pytest.mark.parametrize("soft", [False, True])
@pytest.mark.parametrize("name", ["hidden", "revealed", "empty", "supplied", "negative", "negative fixed ends",
                                  "supplied and negative", "slot pairs"])
def test_log_evidence_equals_enumeration(soft, name):
    toy = Toy.random(11 + soft, soft=soft)
    evidence = conditions(toy)[name]
    actual = toy.call().log_evidence([evidence])
    assert actual.shape == (1,)
    assert abs(actual.item() - toy.log_mass(evidence, evidence)) < TOLERANCE


@pytest.mark.parametrize("soft", [False, True])
def test_event_likelihood_equals_enumeration_with_partly_labelled_facts(soft):
    toy = Toy.random(23 + soft, soft=soft)
    condition = conditions(toy)["revealed"]
    target = ChainEvidence.hidden(2)
    target.fields[0][3] = Points((Point(1, 1),))  # a labelled object start, other fields unknown
    target.fields[1][0] = Values((2,))
    joint = ChainEvidence.hidden(2)
    joint.fields = [list(slot) for slot in condition.fields]
    joint.fields[0][3] = target.fields[0][3]
    joint.fields[1][0] = target.fields[1][0]
    expected = toy.log_mass(condition, condition) - toy.log_mass(joint, condition)
    actual = toy.call().event_nll([target], [condition])
    assert abs(actual.item() - expected) < TOLERANCE


def test_probabilities_sum_to_one_over_the_legal_facts():
    toy = Toy.random(5, soft=True)
    condition = conditions(toy)["negative"]
    call = toy.call()
    total = 0.0
    for fact in [f for f in toy.facts() if toy.holds(condition, 0, f)]:
        event = condition.copy()
        if fact[1] == "inactive":
            event.fields[0] = [Values((fact[0],))] + [Values((toy.tokens,))] * 4
        else:
            event.fields[0] = [Values((fact[0],))] + [Points((p,)) for p in fact[1:]]
        total += math.exp(-call.event_nll([event], [condition]).item())
    assert abs(total - 1.0) < 1e-9
