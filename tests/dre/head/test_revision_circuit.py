"""A document retries only one exact circuit event at a time."""

import math

import pytest
import torch

from dre.circuit.evidence import ChainEvidence, Values
from dre.circuit.oracle import Toy
from dre.head.revision import chosen_scopes
from dre.head.rules import HeldScope, retry_held_values


def test_one_scope_retries_even_when_two_marginal_improvements_have_a_worse_joint():
    # A shared root carries the first slot's value. The next slot has this
    # conditional law at each root, yielding the specified joint over relations.
    mass = torch.tensor([[.16, .06, .02], [.22, .10, .01], [.01, .25, .17]], dtype=torch.float64)
    assert mass[1].sum() > mass[0].sum() and mass[:, 1].sum() > mass[:, 0].sum()
    assert mass[1, 1] < mass[0, 0] < mass[1, 0]
    toy = Toy.random(73, states=3, groups=1, relations=7, tokens=2, bytes_=1, no_relation=6)
    toy.log_initial = mass.sum(1).log()
    toy.initial_gates.zero_()
    toy.log_transition[0] = torch.eye(3).log()
    toy.potentials[0] = mass.new_tensor([[0, 0, 0, -torch.inf, -torch.inf, -torch.inf, -torch.inf],
                                       [-torch.inf, -torch.inf, -torch.inf, 0, 0, 0, -torch.inf]])
    toy.tables[0][:3] = torch.eye(3).log()
    toy.tables[0][3:6] = mass.T.log()
    own = ChainEvidence.hidden(2)
    own.fields[0][0], own.fields[1][0] = Values((0,)), Values((3,))
    logits = torch.tensor([[0., -torch.inf, -torch.inf, 2.], [0., -torch.inf, -torch.inf, 1.]])
    scopes = chosen_scopes(logits, torch.tensor([[0, -1, -1, 1]] * 2), [(0, 0), (0, 1)], 1)
    (result,), _ = retry_held_values(toy.call(), [own], scopes, [[.45] + [.75] * 48])
    assert result.scope.slot == 0 and result.proposed[0] == 1 and result.accepted
    assert result.old_log_probability == pytest.approx((mass[0, 0] / mass[:, 0].sum()).log().item())
    assert result.proposed_log_probability == pytest.approx((mass[1, 0] / mass[:, 0].sum()).log().item())


@pytest.mark.parametrize("invalid", [torch.nan, torch.inf, .125])
def test_invalid_retry_circuit_score_is_not_treated_as_an_ordinary_decision(monkeypatch, invalid):
    from dre.circuit.queries import slot_queries

    toy = Toy.random(73, soft=True)
    own = ChainEvidence.hidden(2)
    own.fields[0][0] = Values((1,))
    scopes = [HeldScope(0, (True, False, False, False, False))]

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
    scope = HeldScope(0, (False, True, False, False, False))
    (result,), _ = retry_held_values(toy.call(), [own], [scope], [[.3] * 49])
    assert result.old_log_probability == -torch.inf
    assert result.accepted


@pytest.mark.parametrize("old_empty", [True, False])
def test_retry_changing_empty_returns_only_the_relation(old_empty):
    toy = Toy.random(73, slots=1, states=1, groups=1, tokens=2, bytes_=1)
    old_relation, new_relation = (0, 1) if old_empty else (1, 0)
    toy.potentials[0].fill_(-torch.inf)
    toy.potentials[0][0, old_relation] = -4
    toy.potentials[0][0, new_relation] = 0
    toy.tables[0].zero_()
    own = ChainEvidence.hidden(1)
    own.fields[0] = [Values((old_relation,))] + [Values((toy.tokens if old_empty else 0,))] * 4
    scope = HeldScope(0, (True,) * 5)
    (result,), _ = retry_held_values(toy.call(), [own], [scope], [[.3] * 25])
    assert result.accepted and result.proposed[0] == new_relation
    assert result.returned == (True, False, False, False, False)
    if old_empty:
        assert result.proposed_log_probability == pytest.approx(-math.log1p(math.exp(-4)))
        assert result.old_log_probability == pytest.approx(result.proposed_log_probability - 4)
