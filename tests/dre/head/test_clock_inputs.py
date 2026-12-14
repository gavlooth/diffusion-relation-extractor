import torch
from dre.head.clock import LevelClock
from dre.head.trajectory import DECISION_SCALARS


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


def test_decision_readouts_do_not_depend_on_the_units_of_their_vector_blocks():
    torch.manual_seed(3)
    clock = LevelClock(8, 24).double()
    memory, current = torch.randn(4, 8, dtype=torch.double), torch.randn(4, 24, dtype=torch.double)
    scalars = torch.rand(4, len(DECISION_SCALARS), dtype=torch.double)
    law = torch.softmax(torch.randn(4, 7, dtype=torch.double), -1)
    # Rescale in the rms >> sqrt(eps) regime (eps=1e-5); the current read's pools arrive normalised.
    logits, hidden = clock.readout(memory * 1e3, current, scalars, law * 1e3)
    scaled_logits, scaled_hidden = clock.readout(memory * 1e6, current, scalars, law * 5e4)
    torch.testing.assert_close(scaled_logits, logits, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(scaled_hidden, hidden, rtol=1e-9, atol=1e-9)


def test_unit_scale_uses_rms_norm_eps_with_bounded_zero_gradient():
    import math
    from dre.head.trajectory import unit_scale

    block = torch.zeros(2, 8, requires_grad=True)
    scaled = unit_scale(block)
    scaled.sum().backward()
    torch.testing.assert_close(block.grad, torch.full_like(block, 1.0 / math.sqrt(1e-5)))


def test_scalar_groups_keep_raw_values_beside_two_layer_lifts_of_32_or_48_channels():
    from dre.head.revision import RevisionNetwork
    from dre.head.trajectory import DECISION_GROUP_SIZES

    model = LevelClock(512, 530)
    widths = [(group[0].in_features, group[0].out_features, group[2].out_features)
              for group in model.readout.scalar_groups]
    assert widths == [(size, 32 if size <= 2 else 48, 32 if size <= 2 else 48) for size in DECISION_GROUP_SIZES]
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
