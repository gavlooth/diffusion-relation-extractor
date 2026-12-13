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
    model = ActionValues(8, 24, 6, 4)
    memory = torch.randn(3, 8, requires_grad=True)
    current = torch.randn(3, 24, requires_grad=True)
    scalars = torch.randn(3, len(DECISION_SCALARS), requires_grad=True)
    law = torch.full((3, 7), 1 / 7, requires_grad=True)
    clock = torch.randn(3, 8, requires_grad=True)
    level = torch.rand(3, dtype=torch.float64, requires_grad=True)
    slots = torch.randn(3, 3, 6, requires_grad=True)
    features = torch.randn(3, 3, 4, requires_grad=True)
    valid = torch.tensor([[False, False, False], [True, False, False], [True, True, True]])
    inputs = (memory, current, scalars, law, clock, level, slots, features, valid)
    _, history = model(*inputs, None)
    history.retain_grad()
    advantage, _ = model(*inputs, history)
    without_history, _ = model(*inputs, None)
    assert advantage.shape == (3,)
    assert advantage.dtype == torch.float64
    assert not torch.equal(advantage, without_history)
    advantage.sum().backward()
    assert history.grad.abs().sum() > 0
    assert model.readout.recurrent.weight_hh.grad.abs().sum() > 0
    assert model.readout.next_level_lift[0].weight.grad.abs().sum() > 0
    assert model.readout.slot_query.weight.grad.abs().sum() > 0
    assert all(value.grad is None for value in inputs[:-1])


def test_finish_masks_padding_and_reads_empty_canvases():
    model = ActionValues(8, 24, 6, 4)
    inputs = (torch.rand(2, 8), torch.rand(2, 24), torch.rand(2, len(DECISION_SCALARS)),
              torch.ones(2, 1), torch.rand(2, 8), torch.rand(2))
    slots = torch.randn(2, 3, 6)
    features = torch.randn(2, 3, 4)
    valid = torch.zeros(2, 3, dtype=torch.bool)
    padded = model(*inputs, slots, features, valid, None)
    empty = model(*inputs, slots[:, :0], features[:, :0], valid[:, :0], None)
    torch.testing.assert_close(padded, empty)


def test_clock_retains_remaining_fraction_and_memory_gradient():
    clock = LevelClock(8, 24)
    memory = torch.randn(4, 8, requires_grad=True)
    current = torch.randn(4, 24, requires_grad=True)
    scalars = torch.randn(4, len(DECISION_SCALARS))
    law = torch.ones(4, 1, requires_grad=True)
    levels = torch.full((4,), .75, dtype=torch.float64)
    logits, expected_hidden = clock.readout(memory, current, scalars, law)
    next_levels, hidden = clock(memory, current, levels, scalars, law, [5] * 4)
    torch.testing.assert_close(next_levels, levels * torch.sigmoid(-logits.double()), rtol=0, atol=0)
    torch.testing.assert_close(hidden, expected_hidden)
    next_levels.sum().backward()
    assert memory.grad.abs().sum() > 0
    assert current.grad.abs().sum() > 0
    assert law.grad is None


def test_slowdown_compares_successive_reductions_and_ignores_absent_history():
    from dre.head.trajectory import refinement_progress
    scalars = torch.zeros(3, len(DECISION_SCALARS) - 4)
    scalars[:, [7, 4]] = torch.tensor([.25, .125])
    previous = torch.tensor([[.375, .5, .25, .125]]).expand(3, -1)
    progress = refinement_progress(scalars, previous, [0, 1, 2])
    torch.testing.assert_close(progress[:, -4:], torch.tensor([
        [0., 0., 0., 0.], [.125, .375, 0., 0.], [.125, .375, .125, -.25]]))


def test_first_slot_query_reads_the_clock_when_the_stop_memory_is_empty():
    model = ActionValues(8, 24, 6, 4)
    inputs = (torch.randn(2, 8), torch.randn(2, 24), torch.randn(2, len(DECISION_SCALARS)),
              torch.full((2, 7), 1 / 7), torch.randn(2, 8), torch.rand(2, dtype=torch.float64),
              torch.randn(2, 3, 6), torch.randn(2, 3, 4), torch.ones(2, 3, dtype=torch.bool))
    advantage, _ = model(*inputs, None)
    advantage.sum().backward()
    grad = model.readout.slot_query.weight.grad
    assert grad[:, :8].eq(0).all()  # an empty previous state contributes nothing
    assert grad[:, 8:].abs().sum() > 0  # the clock's read of this call chooses the slots


def test_decision_readouts_do_not_depend_on_the_units_of_their_vector_blocks():
    torch.manual_seed(3)
    clock = LevelClock(8, 24).double()
    memory, current = torch.randn(4, 8, dtype=torch.double), torch.randn(4, 24, dtype=torch.double)
    scalars = torch.rand(4, len(DECISION_SCALARS), dtype=torch.double)
    law = torch.softmax(torch.randn(4, 7, dtype=torch.double), -1)
    logits, hidden = clock.readout(memory, current, scalars, law)
    # The current read's pools arrive normalised and its scalars raw, so only memory and law are rescaled.
    scaled_logits, scaled_hidden = clock.readout(memory * 1e3, current, scalars, law * 50)
    torch.testing.assert_close(scaled_logits, logits, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(scaled_hidden, hidden, rtol=1e-9, atol=1e-9)


def test_scalar_groups_keep_raw_values_beside_two_layer_lifts_of_32_or_48_channels():
    from dre.head.revision import RevisionNetwork
    from dre.head.trajectory import DECISION_GROUP_SIZES

    model = ActionValues(512, 530, 6, 4)
    widths = [(group[0].in_features, group[0].out_features, group[2].out_features)
              for group in model.readout.scalar_groups]
    assert widths == [(size, 32 if size <= 2 else 48, 32 if size <= 2 else 48) for size in DECISION_GROUP_SIZES]
    assert (model.readout.next_level_lift[0].in_features, model.readout.next_level_lift[2].out_features) == (1, 32)
    # Memory, the raw part of the current read, raw scalars, lifts, count law and its lift.
    assert model.readout.input_width == 512 + 530 + len(DECISION_SCALARS) + 224 + 257 + 256
    revision = RevisionNetwork(512, 512, 512)
    assert [layer[2].out_features for layer in revision.widen] == [48, 48, 32, 32]


def test_decision_readouts_read_only_the_raw_part_of_the_current_read():
    torch.manual_seed(5)
    clock = LevelClock(8, 24).double()
    memory = torch.randn(2, 8, dtype=torch.double)
    current = torch.randn(2, 30, dtype=torch.double)
    scalars = torch.rand(2, len(DECISION_SCALARS), dtype=torch.double)
    law = torch.softmax(torch.randn(2, 7, dtype=torch.double), -1)
    changed = current.clone()
    changed[:, 24:] += 100  # the document memory's own scalar lifts follow its raw part
    torch.testing.assert_close(clock.readout(memory, changed, scalars, law)[0],
                               clock.readout(memory, current, scalars, law)[0], rtol=0, atol=0)
