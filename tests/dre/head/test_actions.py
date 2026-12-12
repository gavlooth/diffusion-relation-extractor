import torch

from dre.head.actions import ActionValues, choose_opening_actions
from dre.head.clock import LevelClock
from dre.head.rules import OpeningDecision, slot_birth_plan
from dre.head.trajectory import DECISION_SCALARS


def test_count_mode_and_finish_are_separate_and_respect_legal_room():
    law = torch.tensor([[.1, .2, .7], [.1, .2, .7], [.5, .5, 0.],
                        [.1, .2, .7], [.1, .2, .7], [1., 0., 0.]])
    advantage = torch.tensor([-1., 1., 1., 0., 1., 0.])
    existing = torch.tensor([0, 2, 0, 1, 1, 3])
    cap = torch.tensor([False, False, False, True, True, False])
    counts, finish = choose_opening_actions(advantage, law, existing, 3)
    assert counts.tolist() == [2, 1, 0, 2, 2, 0]
    assert finish.tolist() == [False, False, True, True, False, True]
    for row in (3, 4):
        plan = slot_birth_plan(existing_slots=int(existing[row]),
                               decision=OpeningDecision(0., int(counts[row]), .5),
                               last=bool(finish[row]), at_call_cap=bool(cap[row]))
        assert plan.last
        assert plan.cap_terminal == (row == 4)
        assert plan.newborn_count == (2 if row == 4 else 0)


def test_finish_differentiates_through_private_history_only():
    model = ActionValues(8)
    memory = torch.randn(3, 8, requires_grad=True)
    scalars = torch.randn(3, len(DECISION_SCALARS), requires_grad=True)
    level = torch.rand(3, dtype=torch.float64, requires_grad=True)
    _, history = model(memory, scalars, level, None)
    history.retain_grad()
    advantage, _ = model(memory, scalars, level, history)
    without_history, _ = model(memory, scalars, level, None)
    assert advantage.shape == (3,)
    assert advantage.dtype == torch.float64
    assert not torch.equal(advantage, without_history)
    advantage.sum().backward()
    assert history.grad.abs().sum() > 0
    assert model.readout.recurrent.weight_hh.grad.abs().sum() > 0
    assert model.readout.next_level_lift.weight.grad.abs().sum() > 0
    assert memory.grad is None
    assert scalars.grad is None
    assert level.grad is None


def test_clock_retains_remaining_fraction_and_memory_gradient():
    clock = LevelClock(8)
    memory = torch.randn(4, 8, requires_grad=True)
    scalars = torch.randn(4, len(DECISION_SCALARS))
    expected = torch.sigmoid(-clock.readout(memory, scalars).double())
    ratios = clock.ratio(memory, scalars)
    torch.testing.assert_close(ratios, expected, rtol=0, atol=0)
    ratios.sum().backward()
    assert memory.grad.abs().sum() > 0
