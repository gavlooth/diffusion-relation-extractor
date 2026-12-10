"""Each simultaneously proposed group keeps an exact old/new circuit comparison."""

import pytest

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
