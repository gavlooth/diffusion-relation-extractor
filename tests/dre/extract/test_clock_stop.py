"""Corruption-level meaning, paired stop labels, gradients and document isolation."""

import math
from types import SimpleNamespace

import pytest
import torch
from torch.func import functional_call

from dre.head.clock import LevelClock
from dre.head.keep import GoldFact
from dre.head.stop import TrajectoryStop
from dre.head.trajectory import DECISION_SCALARS
from dre.testing.gradients import assert_gradients
from dre.train.labels_clock import (clock_label, frozen_process, inverse_unresolved_curve,
                                     ClockLabel, clock_stop_loss, labelled_fact_ids, paired_stop_labels,
                                     stop_label, unresolved_curve)

from test_reverse import small_process


def fact(label=1, subjects=((0, 1),), objects=((2, 3),)):
    return SimpleNamespace(canonical=GoldFact(label, subjects, objects))


def test_inverse_is_the_keyed_forward_curve_including_missing_facts():
    lifetimes, weights = (.9, .6, .2), (5, 3, 5)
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


def test_terminal_identity_matching_uses_aliases_and_deduplicates_facts():
    facts = [fact(subjects=((0, 1), (4, 5))), fact(2)]
    assert labelled_fact_ids([[1, 0, 1, 2, 3], [1, 4, 5, 2, 3], [0, -1, -1, -1, -1],
                              [2, 0, 1, 2, -1]], facts, 0) == frozenset({0})


def test_stop_label_credits_only_new_distinct_labelled_facts_not_false_additions():
    facts = [fact(subjects=((0, 1), (4, 5))), fact(2)]
    first, alias, second, wrong = [1, 0, 1, 2, 3], [1, 4, 5, 2, 3], [2, 0, 1, 2, 3], [9, 0, 1, 2, 3]
    label = stop_label(finish=[first], continued=[alias, wrong], facts=facts, no_relation=0, fully_labelled=True)
    assert label.stop and label.added == frozenset() and label.false_added == frozenset({tuple(wrong)})
    label = stop_label(finish=[first], continued=[second], facts=facts, no_relation=0, fully_labelled=True)
    assert not label.stop and label.added == frozenset({1}) and label.lost == frozenset({0})
    label = stop_label(finish=[first], continued=[], facts=facts, no_relation=0, fully_labelled=True)
    assert label.stop and label.lost == frozenset({0})
    assert stop_label(finish=[], continued=[first], facts=facts, no_relation=0, fully_labelled=False) is None


@pytest.mark.parametrize('kind', [LevelClock, TrajectoryStop])
def test_readout_parameters_and_memory_have_correct_gradients(kind):
    torch.manual_seed(7)
    head = kind(3).double()
    parameters = dict(head.named_parameters())
    flat = torch.cat([value.detach().flatten() for value in parameters.values()])
    scalars = torch.randn(2, len(DECISION_SCALARS), dtype=torch.double)

    def run(values, memory):
        own, first = {}, 0
        for name, value in parameters.items():
            own[name] = values[first:first + value.numel()].reshape(value.shape)
            first += value.numel()
        args = (memory, [.7, .4], scalars, [3, 3]) if kind is LevelClock else (memory, scalars)
        return functional_call(head, own, args)

    assert_gradients(run, flat, torch.randn(2, 3, dtype=torch.double))


def test_learned_levels_are_strict_even_at_saturated_outputs_and_after_many_calls():
    clock = LevelClock(3)
    memory = torch.randn(2, 3)
    for bias in (-1e6, 1e6):
        with torch.no_grad():
            clock.readout.output.weight.zero_()
            clock.readout.output.bias.fill_(bias)
        levels = torch.tensor([1., math.ldexp(1., -320)], dtype=torch.double)
        next_levels = clock(memory, levels, torch.zeros(2, len(DECISION_SCALARS)), [320, 320])
        assert ((next_levels > 0) & (next_levels < levels)).all()


def test_readouts_do_not_mix_documents_or_trajectories():
    torch.manual_seed(11)
    memory = torch.randn(3, 7)
    clock, stop = LevelClock(7), TrajectoryStop(7)
    changed = memory.clone()
    changed[0] += torch.arange(7)
    scalars = torch.randn(3, len(DECISION_SCALARS))
    torch.testing.assert_close(clock(memory, [.8, .6, .4], scalars, [3]*3)[1:],
                               clock(changed, [.8, .6, .4], scalars, [3]*3)[1:])
    torch.testing.assert_close(stop(memory, scalars)[1:], stop(changed, scalars)[1:])
    torch.testing.assert_close(stop(memory, scalars)[2:], stop(memory[2:], scalars[2:]))


def test_paired_continuations_leave_the_frozen_trajectory_and_keys_unchanged():
    model, process = small_process(13)
    process.max_calls = 3
    facts = [[fact()]]
    with torch.no_grad():
        prepared = process.prepare_call()
        before = frozen_process(process)
        a = paired_stop_labels(process, prepared, facts, [True])
        b = paired_stop_labels(process, prepared, facts, [True])
    assert a == b
    assert a[0].stop == (not bool(a[0].continue_finish - a[0].finish))
    assert process.calls == before.calls and process.levels == before.levels and process.done == before.done
    torch.testing.assert_close(process.state.values, before.state.values)
    torch.testing.assert_close(process.keep_memory, before.keep_memory)
    assert torch.equal(process.generators[0].get_state(), before.generators[0].get_state())
    assert paired_stop_labels(process, prepared, facts, [False]) == [None]
    process.max_calls = 1
    assert paired_stop_labels(process, prepared, facts, [True]) == [None]


def test_unknown_documents_have_no_decision_loss_and_memory_keeps_its_gradient():
    torch.manual_seed(17)
    memory = torch.randn(2, 4, requires_grad=True)
    scalars = torch.randn(2, len(DECISION_SCALARS))
    clock, stop = LevelClock(4), TrajectoryStop(4)
    prepared = SimpleNamespace(next_levels=clock(memory, [.8, .6], scalars, [3, 3]),
                               stop_logits=stop(memory, scalars))
    labels = [ClockLabel(.3, 2, 5, (5,)), None]
    stops = [stop_label(finish=[], continued=[], facts=[fact()], no_relation=0, fully_labelled=True), None]
    loss = clock_stop_loss(prepared, [.8, .6], labels, stops)
    (loss['level_clock'].sum() + loss['trajectory_stop'].sum()).backward()
    assert memory.grad[0].abs().sum() > 0
    assert torch.equal(memory.grad[1], torch.zeros(4))
    assert clock.readout.output.weight.grad.abs().sum() > 0
    assert stop.readout.output.weight.grad.abs().sum() > 0
    assert loss['clock_labelled'] == loss['stop_labelled'] == 1


def test_shared_reverse_call_reads_the_learned_clock_and_last_call_choice():
    model, process = small_process(23)
    process.max_calls = 3
    with torch.no_grad():
        model.level_clock.readout.output.weight.zero_()
        model.level_clock.readout.output.bias.fill_(math.log(3))
        model.trajectory_stop.readout.output.weight.zero_()
        model.trajectory_stop.readout.output.bias.fill_(1)
        finish = process.prepare_call()
        assert finish.births[0].last and finish.births[0].newborn_count == 0
        assert finish.decisions[0].next_level == pytest.approx(.25)
        model.trajectory_stop.readout.output.bias.fill_(-1)
        ordinary = process.prepare_call()
        assert not ordinary.births[0].last
        assert ordinary.decisions[0].next_level == pytest.approx(.25)
    assert process.calls == [0] and process.levels == [1.]


def test_saturated_clock_keeps_a_strict_grid_through_the_machine_call_allowance():
    clock = LevelClock(3)
    with torch.no_grad():
        clock.readout.output.weight.zero_()
        clock.readout.output.bias.fill_(1e6)
        memory, scalars = torch.zeros(1, 3), torch.zeros(1, len(DECISION_SCALARS))
        current = torch.ones(1, dtype=torch.double)
        for remaining in range(320, 0, -1):
            successor = clock(memory, current, scalars, [remaining])
            assert 0 < float(successor) < float(current)
            current = successor
