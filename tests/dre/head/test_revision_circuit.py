"""Each simultaneously proposed group keeps an exact old/new circuit comparison."""

import pytest
import torch

from dre.circuit.evidence import ChainEvidence, HIDDEN, Values
from dre.circuit.oracle import Toy
from dre.head.rules import HeldScope, retry_held_values


def test_multiple_slots_compare_their_own_events_under_the_same_released_law():
    toy = Toy.random(73, soft=True)
    call = toy.call()
    own = ChainEvidence.hidden(2)
    own.fields[0][0] = Values((1,))
    own.fields[1][0] = Values((1,))
    scopes = [[HeldScope(slot, (True, False, False, False, False)) for slot in range(2)]]
    result = retry_held_values(call, [own], scopes, [[.3] * 49])
    released = own.copy()
    for slot in range(2):
        released.fields[slot][0] = HIDDEN
    normalizer = toy.log_mass(released, released)
    for slot in range(2):
        old, new = released.copy(), released.copy()
        old.fields[slot][0] = Values((1,))
        new.fields[slot][0] = Values((result.samples[0].facts[slot][0],))
        assert result.old_log_probabilities[0][slot] == pytest.approx(toy.log_mass(old, released) - normalizer, abs=1e-10)
        assert result.proposed_log_probabilities[0][slot] == pytest.approx(toy.log_mass(new, released) - normalizer, abs=1e-10)
        assert result.evidence[0].fields[slot][1:] == own.fields[slot][1:]
        if result.accepted[0][slot]:
            assert result.proposed_log_probabilities[0][slot] > result.old_log_probabilities[0][slot]
        else:
            assert result.evidence[0].fields[slot] == own.fields[slot]


@pytest.mark.parametrize("invalid", [torch.nan, torch.inf, .125])
def test_invalid_retry_circuit_score_is_not_treated_as_an_ordinary_decision(monkeypatch, invalid):
    from dre.circuit.queries import slot_queries

    toy = Toy.random(73, soft=True)
    own = ChainEvidence.hidden(2)
    own.fields[0][0] = Values((1,))
    scopes = [[HeldScope(0, (True, False, False, False, False))]]

    def corrupted(pass_, queries):
        answer = slot_queries(pass_, queries)
        answer.log_evidence[-1] = answer.log_condition[0] + invalid
        return answer

    monkeypatch.setattr("dre.head.rules.slot_queries", corrupted)
    with pytest.raises(ValueError, match="invalid joint revision"):
        retry_held_values(toy.call(), [own], scopes, [[.3] * 49])


def test_retry_can_replace_an_impossible_old_event():
    toy = Toy.random(73, soft=True)
    own = ChainEvidence.hidden(2)
    own.fields[0][1] = Values(())  # No positive endpoint can meet the old condition.
    scopes = [[HeldScope(0, (False, True, False, False, False))]]
    result = retry_held_values(toy.call(), [own], scopes, [[.3] * 49])
    assert result.old_log_probabilities == [[-torch.inf]]
    assert result.accepted == [[True]]


def test_union_observation_matches_exact_enumeration_and_never_changes_events():
    from dre.head.rules import RetryInteractions, RetryResult, accepts_retry
    toy = Toy.random(73, soft=True)
    call = toy.call()
    released = ChainEvidence.hidden(2)
    normalizer = toy.log_mass(released, released)
    old, new = released.copy(), released.copy()
    before, after = [], []
    for slot in range(2):
        logs = []
        for relation in range(call.classes(0)):
            event = released.copy()
            event.fields[slot][0] = Values((relation,))
            logs.append(toy.log_mass(event, released) - normalizer)
        least, most = min(range(len(logs)), key=logs.__getitem__), max(range(len(logs)), key=logs.__getitem__)
        old.fields[slot][0], new.fields[slot][0] = Values((least,)), Values((most,))
        before.append(logs[least])
        after.append(logs[most])
        assert accepts_retry(old_log_probability=before[-1], proposed_log_probability=after[-1],
                             same_event=False, log_normaliser=normalizer, slots=2)
    scopes = [[HeldScope(slot, (True, False, False, False, False)) for slot in range(2)]]
    result = RetryResult(scopes, [], [before], [after], [[True, True]], [new], torch.empty(0))
    snapshot = old.copy(), new.copy()
    observer = RetryInteractions()
    observer(call, [old], result)
    joint_before = toy.log_mass(old, released) - normalizer
    joint_after = toy.log_mass(new, released) - normalizer
    assert observer.report["multi_accepted_document_calls"] == 1
    assert observer.report["joint_log_gain_sum"] == pytest.approx(joint_after - joint_before, abs=1e-10)
    assert observer.report["individual_log_gain_sum"] == pytest.approx(sum(after) - sum(before), abs=1e-10)
    resolution = torch.finfo(torch.float32).eps * (1 + max(abs(normalizer), abs(normalizer + joint_before),
                                                         abs(normalizer + joint_after))) * (1 + 2 * 5)
    assert observer.report["union_below_product"] == int(joint_after < sum(after) - resolution)
    assert (old, new) == snapshot
