"""Corruption-level meaning, gradients and document isolation."""

import math
from types import SimpleNamespace

import pytest
import torch
from torch.func import functional_call
from dre.head.clock import LevelClock
from dre.head.keep import GoldFact
from dre.head.trajectory import DECISION_SCALARS
from dre.testing.gradients import assert_gradients
from dre.train.labels_clock import ClockLabel, clock_label, clock_loss, inverse_unresolved_curve, unresolved_curve

from test_reverse import small_process


def fact(label=1, subjects=((0, 1),), objects=((2, 3),)):
    return SimpleNamespace(canonical=GoldFact(label, subjects, objects))


def test_inverse_is_the_keyed_forward_curve_including_missing_facts():
    lifetimes, weights = (.9, .6, .2), ((True,) * 5, (True, True, True, False, False), (True,) * 5)
    for level in (0., .03, .2, .5, .6, .8):
        share = unresolved_curve(level, lifetimes, weights)
        assert inverse_unresolved_curve(share, lifetimes, weights) == pytest.approx(level)
    # Deletion matters: at t=.5 the last fact contributes all five fields.
    assert unresolved_curve(.5, lifetimes, weights) == pytest.approx((5*.5/.9 + 3*.5/.6 + 5)/13)
    assert inverse_unresolved_curve(1., lifetimes, weights) == .9
    assert inverse_unresolved_curve(.3, (), ()) is None
    assert unresolved_curve(.5, (), ()) is None
    assert inverse_unresolved_curve(0., (0., .5)) == 0.


def test_clock_counts_absent_facts_and_does_not_count_duplicates_twice():
    facts = [fact(), fact(2, ((4, 5),), ((6, 7),))]
    result = clock_label(held=[[1, 0, 1, 2, 3], [1, 0, 1, 2, 3]], supplied=[[False]*5]*2,
                         facts=facts, lifetimes=(.9, .6), level=.8, fully_labelled=True)
    assert (result.unresolved, result.eligible) == (5, 10)
    assert unresolved_curve(result.level, (.9, .6)) == pytest.approx(.5)
    assert clock_label(held=[], supplied=[], facts=facts, lifetimes=(.9, .6), level=.8,
                       fully_labelled=False) is None


def test_clock_keeps_paired_aliases_and_excludes_only_supplied_fields():
    facts = [fact(subjects=((0, 1), (4, 5)))]
    result = clock_label(held=[[1, 0, 5, 2, -1]], supplied=[[True, False, False, False, False]],
                         facts=facts, lifetimes=(.8,), level=.9, fully_labelled=True)
    # The two subject endpoints cannot both be right through different aliases.
    assert (result.unresolved, result.eligible) == (2, 4)
    assert result.level == pytest.approx(.4)
    assert clock_label(held=[[1, 0, 1, 2, 3]], supplied=[[True]*5], facts=facts,
                       lifetimes=(.8,), level=.9, fully_labelled=True) is None
    clear = clock_label(held=[[1, 0, 1, 2, 3]], supplied=[[False]*5], facts=facts,
                        lifetimes=(.8,), level=.9, fully_labelled=True)
    hidden = clock_label(held=[], supplied=[], facts=facts, lifetimes=(.8,), level=.3, fully_labelled=True)
    assert 0 < clear.level < .9
    assert 0 < hidden.level < .3


@pytest.mark.parametrize(("field", "share"), [(1, .25), (2, .75), (3, .25), (4, .75)])
def test_clock_inverts_actual_sorted_reveal_for_a_single_eligible_side(field, share):
    eligible = tuple(i == field for i in range(5))
    assert unresolved_curve(.4, (.8,), (eligible,)) == pytest.approx(share)
    assert inverse_unresolved_curve(share, (.8,), (eligible,)) == pytest.approx(.4)


@pytest.mark.parametrize(("field", "level"), [(1, .8 * math.sqrt(.5)), (2, .8 * (1 - math.sqrt(.5)))])
def test_clock_label_uses_the_one_eligible_side_after_placement(field, level):
    a, b = [1, 0, 1, 2, 3], [2, 4, 5, 6, 7]
    b[field] = -1
    fixed = [[i != field for i in range(5)]] * 2
    label = clock_label(held=[a, b], supplied=fixed, facts=[fact(), fact(2, ((4, 5),), ((6, 7),))],
                        lifetimes=(.8, .8), level=.9, fully_labelled=True)
    assert (label.unresolved, label.eligible) == (1, 2)
    assert label.level == pytest.approx(level)


def test_readout_parameters_and_memory_have_correct_gradients():
    torch.manual_seed(7)
    head = LevelClock(3, 2).double()
    parameters = dict(head.named_parameters())
    flat = torch.cat([value.detach().flatten() for value in parameters.values()])
    scalars = torch.randn(2, len(DECISION_SCALARS), dtype=torch.double)
    current = torch.randn(2, 2, dtype=torch.double)
    law = torch.randn(2, 4, dtype=torch.double).softmax(-1)

    def run(values, memory):
        own, first = {}, 0
        for name, value in parameters.items():
            own[name] = values[first:first + value.numel()].reshape(value.shape)
            first += value.numel()
        return functional_call(head, own, (memory, current, [.7, .4], scalars, law, [3, 3]))[0]

    assert_gradients(run, flat, torch.randn(2, 3, dtype=torch.double))


def test_learned_levels_are_strict_even_at_saturated_outputs_and_after_many_calls():
    clock = LevelClock(3, 2)
    memory = torch.randn(2, 3)
    for bias in (-1e6, 1e6):
        with torch.no_grad():
            clock.readout.output.weight.zero_()
            clock.readout.output.bias.fill_(bias)
        levels = torch.tensor([1., math.ldexp(1., -320)], dtype=torch.double)
        next_levels, _ = clock(memory, torch.zeros(2, 2), levels, torch.zeros(2, len(DECISION_SCALARS)),
                               torch.ones(2, 1), [320, 320])
        assert ((next_levels > 0) & (next_levels < levels)).all()


def test_readouts_do_not_mix_documents_or_trajectories():
    torch.manual_seed(11)
    memory = torch.randn(3, 7)
    clock = LevelClock(7, 3)
    changed = memory.clone()
    changed[0] += torch.arange(7)
    scalars = torch.randn(3, len(DECISION_SCALARS))
    current = torch.randn(3, 3)
    law = torch.randn(3, 4).softmax(-1)
    levels, hidden = clock(memory, current, [.8, .6, .4], scalars, law, [3]*3)
    changed_levels, changed_hidden = clock(changed, current, [.8, .6, .4], scalars, law, [3]*3)
    torch.testing.assert_close(levels[1:], changed_levels[1:])
    torch.testing.assert_close(hidden[1:], changed_hidden[1:])
@pytest.mark.parametrize("existing, expected_openings, finish", [(0, 0, True), (1, 0, False)])
@torch.no_grad()
def test_zero_count_mode_finishes_only_the_empty_row(
    monkeypatch, existing, expected_openings, finish,
):
    from dre.train.objective import _resized

    model, process = small_process(23)
    process.max_calls = 3
    _resized(process, [existing])
    if existing:
        process.state.values[0, 0, 0] = model.no_relation
    read = model.count.read

    def zero_mode(inputs, memory):
        logs, updated, current = read(inputs, memory)
        logs.fill_(-10.)
        logs[:, 0] = 0.
        return logs.log_softmax(-1), updated, current

    monkeypatch.setattr(model.count, "read", zero_mode)
    prepared = process.prepare_call()
    assert prepared.births[0].newborn_count == expected_openings
    assert prepared.births[0].last == finish
    if finish:
        process.step()
        assert process.exits == ["natural_stop"]


def test_unknown_documents_have_no_clock_loss_and_memory_keeps_its_gradient():
    torch.manual_seed(17)
    memory = torch.randn(2, 4, requires_grad=True)
    scalars = torch.randn(2, len(DECISION_SCALARS))
    clock = LevelClock(4, 2)
    levels = [.8, .6]
    next_levels, _ = clock(memory, torch.randn(2, 2), levels, scalars, torch.ones(2, 1), [3, 3])
    loss = clock_loss(next_levels, levels, [ClockLabel(.3, 2, 5), None])
    loss.sum().backward()
    assert memory.grad[0].abs().sum() > 0
    assert torch.equal(memory.grad[1], torch.zeros(4))
    assert clock.readout.output.weight.grad.abs().sum() > 0


def test_saturated_clock_keeps_a_strict_grid_through_the_machine_call_allowance():
    clock = LevelClock(3, 2)
    with torch.no_grad():
        clock.readout.output.weight.zero_()
        clock.readout.output.bias.fill_(1e6)
        memory, scalars = torch.zeros(1, 3), torch.zeros(1, len(DECISION_SCALARS))
        current, law = torch.zeros(1, 2), torch.ones(1, 1)
        level = torch.ones(1, dtype=torch.double)
        for remaining in range(320, 0, -1):
            successor, _ = clock(memory, current, level, scalars, law, [remaining])
            assert 0 < float(successor) < float(level)
            level = successor
