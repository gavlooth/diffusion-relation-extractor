import torch

from dre.head.actions import ActionValues, choose_opening_actions
from dre.head.clock import LevelClock
from dre.head.rules import OpeningDecision, slot_birth_plan
from dre.head.trajectory import DECISION_SCALARS


def test_joint_actions_and_clock_start_at_the_old_outputs():
    memory = torch.randn(4, 8)
    scalars = torch.randn(4, len(DECISION_SCALARS))
    law = torch.tensor([[.1, .2, .7], [.5, .5, 0], [.2, .4, .4], [.9, .1, 0]], dtype=torch.float64)
    model = ActionValues(8)
    mode = law.argmax(-1)
    scores = model(memory, scalars, law)
    old_advantage = -model.readout(memory, scalars).double()
    assert scores.dtype == torch.float64
    torch.testing.assert_close(scores.gather(1, mode[:, None]).squeeze(1), old_advantage, rtol=0, atol=0)

    clock = LevelClock(8)
    expected = torch.sigmoid(-clock.readout(memory, scalars).double())
    torch.testing.assert_close(clock.ratio(memory, scalars, [0, 1, 2, 256]), expected, rtol=0, atol=0)


def test_opening_actions_preserve_finish_and_cap_rules_and_respect_legal_room():
    law = torch.tensor([
        [.2, .5, .3],   # Learned value can change an ordinary opening.
        [.2, .5, .3],   # Empty with a genuine singleton mode.
        [.7, .3, 0.],  # Empty with zero mode finishes even with a positive action score.
        [.2, .5, .3],   # Finish wins a zero-valued tie.
        [.2, .5, .3],   # The posterior mode wins a continuation tie.
        [1., 0., 0.],  # Underflow is legal for n=1 but padding n=2 is not.
        [.2, .5, .3],   # At the cap only finish and the ordinary mode compete.
        [.2, .5, .3],   # At the cap a compulsory birth still uses the mode.
        [.2, .5, .3],   # At the cap prefer a natural finish to a ceiling finish.
    ], dtype=torch.float64)
    scores = torch.tensor([
        [0., 1., 2.], [5., -2., -1.], [-3., 2., -2.5], [-1., -1., 0.], [1., 1., 0.],
        [0., 1., 10.], [0., 1., 2.], [3., -1., 2.], [0., -1., 2.],
    ], dtype=torch.float64)
    existing = torch.tensor([1, 0, 0, 1, 1, 2, 1, 0, 1])
    cap = torch.tensor([False] * 6 + [True] * 3)
    counts, finish = choose_opening_actions(scores, law, existing, 3, cap)
    assert counts.tolist() == [2, 1, 0, 1, 1, 1, 1, 1, 1]
    assert finish.tolist() == [False, False, True, True, False, False, False, False, True]
    for row in (6, 7, 8):
        plan = slot_birth_plan(existing_slots=int(existing[row]),
                               decision=OpeningDecision(0., int(counts[row]), .5),
                               last=bool(finish[row]), at_call_cap=bool(cap[row]))
        assert plan.last
        assert plan.cap_terminal == (row != 8)
        assert plan.newborn_count == int(row != 8)


def test_initial_inventory_prevents_singleton_override_and_preserves_populated_choices():
    law = torch.tensor([[.1, .2, .7], [.1, .2, .7], [.5, .5, 0.], [1., 0., 0.]])
    scores = torch.tensor([[0., 9., 1.]]).expand(4, -1)
    counts, finish = choose_opening_actions(scores, law, torch.tensor([0, 1, 0, 3]), 3,
                                            torch.tensor([False, False, True, False]))
    assert counts.tolist() == [2, 1, 0, 0]
    assert finish.tolist() == [False, False, True, True]


def test_action_gradients_reach_each_readout_and_openings_condition_the_clock():
    model, clock = ActionValues(8), LevelClock(8)
    memory = torch.randn(3, 8, requires_grad=True)
    scalars = torch.randn(3, len(DECISION_SCALARS), requires_grad=True)
    law = torch.tensor([[.1, .3, .6], [.6, .3, .1], [.3, .4, .3]], dtype=torch.float64,
                       requires_grad=True)
    # The zero-initialized coefficients learn on the first update; the count
    # basis starts receiving gradients once a residual path is nonzero.
    model(memory, scalars, law)[:, 1].sum().backward()
    for layer in (model.posterior_lift, model.count_coefficients, model.local_coefficients):
        assert layer.weight.grad.abs().sum() > 0
    assert law.grad is None
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.count_coefficients.weight.copy_(torch.eye(8))
    model(memory, scalars, law)[:, 1].sum().backward()
    assert model.count_basis[0].weight.grad.abs().sum() > 0
    assert memory.grad.abs().sum() > 0
    assert scalars.grad.abs().sum() > 0

    ratios = clock.ratio(memory, scalars, [0, 1, 2])
    ratios.sum().backward()
    assert clock.opening_lift.weight.grad.abs().sum() > 0
    with torch.no_grad():
        clock.opening_lift.weight.sub_(clock.opening_lift.weight.grad)
        ratios = clock.ratio(memory[:1].expand(2, -1), scalars[:1].expand(2, -1), [0, 2])
    assert ratios[0] != ratios[1]
