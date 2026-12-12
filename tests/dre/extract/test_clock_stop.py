"""Corruption-level meaning, paired action labels, gradients and document isolation."""

import math
from types import SimpleNamespace

import pytest
import torch
from torch.func import functional_call

from dre.extract.ontology import Ontology
from dre.extract.reverse import PreparedCall
from dre.head.clock import LevelClock
from dre.head.keep import GoldFact
from dre.head.rules import OpeningDecision, slot_birth_plan
from dre.head.actions import ActionValues
from dre.head.trajectory import DECISION_SCALARS
from dre.testing.gradients import assert_gradients
from dre.train.labels_clock import (ClockLabel, ActionLabel, ActionProbe, clock_label, clock_loss,
                                    finish_suffix, inverse_unresolved_curve, action_label, unresolved_curve)

from test_reverse import small_process
from test_run import _project, _record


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


def _readout_case():
    ontology, record = Ontology(), _record()
    extraction = SimpleNamespace(record=record, boundaries=list(range(len(record["text"]) + 1)))
    right, wrong = [ontology.relation_index("redocred", f"redocred:{key}") for key in ("P27", "P17")]
    document = SimpleNamespace(record=record, trusted_facts=[(0, 2, right), (1, 2, right)])
    return ontology, document, _project(extraction, ontology), right, wrong


def _draw(*tuples, call=1):
    return SimpleNamespace(drawn=list(tuples), scores=[1.] * len(tuples), call=call)


def test_legal_terminal_projection_reverses_the_raw_wrong_tuple_comparison():
    ontology, doc, project, right, wrong = _readout_case()
    correct = ((right, 0, 3, 15, 19), (right, 8, 11, 15, 19))
    # Same sign reversal as real-small-1: the raw tuple comparison prefers
    # the arm removing more wrong tuples, but its removals include invalid spans.
    before = _draw(*correct, (wrong, 3, 3, 15, 19), (wrong, 8, 4, 15, 19), (wrong, 9, 3, 15, 19))
    after = _draw(*correct, (wrong, 0, 3, 15, 19), (wrong, 8, 11, 15, 19))
    out = action_label(doc, ontology, project, before, after, [])
    assert out.chosen == (2, 0, 0)
    assert out.alternative == (2, 2, 0)
    assert out.advantage < 0


def test_losing_right_facts_cannot_be_hidden_by_adding_a_wrong_fact():
    ontology, doc, project, right, wrong = _readout_case()
    a, b = (right, 0, 3, 15, 19), (right, 8, 11, 15, 19)
    out = action_label(doc, ontology, project, _draw(a, b), _draw(a, (wrong, *b[1:])), [])
    assert out.chosen == (2, 0, 0) and out.alternative == (1, 1, 1)
    assert out.advantage == -.5


def test_empty_trusted_gold_rewards_removing_the_last_wrong_fact_but_partial_does_not():
    ontology, doc, project, _, wrong = _readout_case()
    a = _draw((wrong, 0, 3, 15, 19))
    doc.trusted_facts = []
    assert action_label(doc, ontology, project, a, _draw(), []).advantage == 1.
    doc.trusted_facts = None
    assert action_label(doc, ontology, project, a, _draw(), []) is None


@pytest.mark.parametrize("improves", [True, False])
def test_suffix_scores_the_policy_terminal_only(improves):
    ontology, doc, project, right, _ = _readout_case()
    a, b = (right, 0, 3, 15, 19), (right, 8, 11, 15, 19)

    class Process:
        calls, done, exits, max_calls, counts = [0], [False], [None], 3, [1]
        state = SimpleNamespace(values=torch.tensor([[a]]))
        previous_actions = [[0, 0, 0]]

        def prepare_call(self):
            decision = OpeningDecision(0., 0, .5)
            birth = slot_birth_plan(existing_slots=1, decision=decision, last=False,
                                    at_call_cap=self.calls[0] + 1 == self.max_calls)
            return PreparedCall(None, [], [], None, None, [birth], [decision], None, None, None, None)

        def apply_openings(self, prepared):
            self.birth = prepared.births[0]

        def content_frame(self):
            return self.state

        def refine(self, frame, prepared):
            assert frame is self.state
            self.calls[0] += 1
            self.done[0] = self.birth.last
            assert self.done[0] == (self.calls[0] == 3)
            self.previous_actions[0] = [0, 0, 1]  # Accepted retry, no birth.
            if not self.done[0]:
                return [_draw(a, call=self.calls[0])]
            self.exits[0] = "call_cap" if self.birth.cap_terminal else "natural_stop"
            out = _draw(a, b, call=3) if improves else _draw(a, call=3)
            return [out]

    process = Process()
    continued = finish_suffix(process, process.prepare_call())
    out = action_label(doc, ontology, project, _draw(a), continued, [])
    assert out.advantage == pytest.approx(1/3 if improves else 0.)
    assert process.exits == ["call_cap"]


def test_action_advantage_holds_the_sibling_answer_constant():
    ontology, doc, project, right, wrong = _readout_case()
    a, b = (right, 0, 3, 15, 19), (right, 8, 11, 15, 19)
    sibling = _draw(b, (wrong, 15, 19, 0, 3))
    sibling.scores[1] = .8
    # On a single trajectory this swap is a tie. With a fixed sibling, the
    # first answer retains both right facts and the second only one.
    assert action_label(doc, ontology, project, _draw(a), _draw(b), []).advantage == 0
    label = action_label(doc, ontology, project, _draw(a), _draw(b), [sibling])
    assert label.chosen == (2, 0, 0) and label.alternative == (1, 0, 1)


@pytest.mark.parametrize('kind', [LevelClock, ActionValues])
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
        args = ((memory, [.7, .4], scalars, [3, 3], [0, 1]) if kind is LevelClock else
                (memory, scalars, memory.new_tensor([[.1, .9], [.3, .7]])))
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
        next_levels = clock(memory, levels, torch.zeros(2, len(DECISION_SCALARS)), [320, 320], [1, 0])
        assert ((next_levels > 0) & (next_levels < levels)).all()


def test_readouts_do_not_mix_documents_or_trajectories():
    torch.manual_seed(11)
    memory = torch.randn(3, 7)
    clock, actions = LevelClock(7), ActionValues(7)
    changed = memory.clone()
    changed[0] += torch.arange(7)
    scalars = torch.randn(3, len(DECISION_SCALARS))
    torch.testing.assert_close(clock(memory, [.8, .6, .4], scalars, [3]*3, [0, 1, 2])[1:],
                               clock(changed, [.8, .6, .4], scalars, [3]*3, [0, 1, 2])[1:])
    law = torch.rand(3, 4).softmax(-1)
    torch.testing.assert_close(actions(memory, scalars, law)[1:], actions(changed, scalars, law)[1:])
    torch.testing.assert_close(actions(memory, scalars, law)[2:], actions(memory[2:], scalars[2:], law[2:]))


@pytest.mark.parametrize("call, selected, existing, mode, finish, expected", [
    (0, 0, 0, 1, False, {None}),
    (0, 0, 0, 0, True, {None}),
    (0, 2, 0, 0, True, {None}),
    (1, 1, 1, 1, False, {-1, 0}),
    (1, 2, 1, 1, True, {0, 1}),
    (1, 2, 1, 1, False, {None}),
    (1, 0, 1, 1, True, {None}),
    (3, 3, 1, 1, False, {None}),
    (3, 3, 1, 1, True, {None}),
    (1, 1, 2, 0, True, {0}),
])
def test_probe_compares_distinct_legal_actions_at_the_selected_call_or_earlier_finish(
    call, selected, existing, mode, finish, expected,
):
    process = SimpleNamespace(calls=[call], counts=[existing], max_calls=4, max_slots=2, seeds=[13])
    decision = OpeningDecision(float(mode), mode, .5)
    birth = slot_birth_plan(existing_slots=existing, decision=decision, last=finish, at_call_cap=call == 3)
    logs = torch.full((1, 3 - existing), -1000., dtype=torch.double)
    logs[0, mode] = 0.
    prepared = SimpleNamespace(decisions=[decision], births=[birth], count_law=logs.exp(),
                               count_log_probabilities=logs)
    probe = ActionProbe(0, selected)
    action = probe.alternative_action(process, prepared, 0)
    assert action in expected
    assert action == probe.alternative_action(process, prepared, 0)


@pytest.mark.parametrize("existing, expected_openings, finish", [(0, 0, True), (1, 1, False)])
@torch.no_grad()
def test_zero_count_mode_finishes_only_the_empty_row_when_actions_favor_growth(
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
        logs, updated = read(inputs, memory)
        logs.fill_(-10.)
        logs[:, 0] = 0.
        return logs.log_softmax(-1), updated

    def favor_one(memory, scalars, law):
        scores = torch.zeros_like(law)
        scores[:, 1] = 1.
        return scores

    monkeypatch.setattr(model.count, "read", zero_mode)
    monkeypatch.setattr(model.actions, "forward", favor_one)
    prepared = process.prepare_call()
    assert prepared.births[0].newborn_count == expected_openings
    assert prepared.births[0].last == finish
    if finish:
        assert ActionProbe(0, 1).alternative_action(process, prepared, 0) is None
        process.step()
        assert process.exits == ["natural_stop"]


def test_paired_finish_preserves_the_original_trajectory_and_fits_the_signed_difference():
    from dre.train.objective import _probe_call, _resized

    model, process = small_process(13)
    process.max_calls = 3
    _resized(process, [1])
    probe = ActionProbe(0, 0)
    with torch.no_grad():
        model.actions.readout.output.weight.zero_()
        model.actions.readout.output.bias.fill_(-.25)
        prepared = process.prepare_call()
        values = process.state.values.clone()
        key = process.generators[0].get_state()
        probe.begin(*_probe_call(process, 0, prepared), -1)
        probe.complete(*_probe_call(process, 0, prepared))
    assert probe.alternative.call == 1 and probe.chosen.call == 3
    assert process.calls == [0] and torch.equal(process.state.values, values)
    assert torch.equal(process.generators[0].get_state(), key)
    lost_right = ActionLabel((2, 0, 0), (1, 1, 1))
    loss = probe.loss(model, lost_right)
    assert loss.item() == pytest.approx((-.25 - (-.5)) ** 2)
    loss.backward()
    assert model.actions.readout.output.bias.grad.item() == pytest.approx(.5)


def test_positive_alternative_recomputes_its_clock_and_learns_from_a_count_contrast(monkeypatch):
    from dre.train import labels_clock
    from dre.train.objective import _probe_call, _resized

    model, process = small_process(23)
    process.max_calls = 3
    process.max_slots = 3
    _resized(process, [1])
    probe = ActionProbe(0, 0)
    with torch.no_grad():
        model.actions.readout.output.weight.zero_()
        model.actions.readout.output.bias.fill_(-.25)
        model.level_clock.opening_lift.weight.fill_(1.)
        prepared = process.prepare_call()
        chosen = prepared.births[0].newborn_count
        alternative = 2 if chosen == 1 else 1
        expected = model.level_clock(prepared.document_memory, process.levels,
                                     prepared.decision_scalars, [3], [alternative])
        assert not torch.equal(prepared.next_levels, expected)
        calls = []
        run = labels_clock.run_call

        def capture(own, pre):
            calls.append((pre.births[0].newborn_count, pre.births[0].next_level))
            return run(own, pre)

        monkeypatch.setattr(labels_clock, "run_call", capture)
        probe.begin(*_probe_call(process, 0, prepared), alternative)
        assert calls[0] == (alternative, expected.item())
        assert process.counts == [1] and process.calls == [0]
    loss = probe.loss(model, ActionLabel((0, 1, 1), (1, 0, 0)))
    loss.backward()
    assert model.actions.local_coefficients.weight.grad.abs().sum() > 0
    assert model.actions.readout.output.bias.grad.item() == 0
    assert model.count.count_readout_output.weight.grad is None


def test_unknown_documents_have_no_clock_loss_and_memory_keeps_its_gradient():
    torch.manual_seed(17)
    memory = torch.randn(2, 4, requires_grad=True)
    scalars = torch.randn(2, len(DECISION_SCALARS))
    clock = LevelClock(4)
    levels = [.8, .6]
    loss = clock_loss(clock(memory, levels, scalars, [3, 3], [1, 0]), levels, [ClockLabel(.3, 2, 5), None])
    loss.sum().backward()
    assert memory.grad[0].abs().sum() > 0
    assert torch.equal(memory.grad[1], torch.zeros(4))
    assert clock.readout.output.weight.grad.abs().sum() > 0


def test_shared_reverse_call_reads_the_learned_clock_and_last_call_choice():
    model, process = small_process(23)
    process.max_calls = 3
    with torch.no_grad():
        model.level_clock.readout.output.weight.zero_()
        model.level_clock.readout.output.bias.fill_(math.log(3))
        model.actions.readout.output.weight.zero_()
        model.actions.readout.output.bias.fill_(1)
        first = process.step()[0]
        assert not first.births.last
        assert len(first.drawn) == first.decision.openings > 0
        assert first.decision.next_level == pytest.approx(.25)
        finish = process.prepare_call()
        assert finish.births[0].last and finish.births[0].newborn_count == 0
        assert finish.decisions[0].next_level == pytest.approx(.25 ** 2)
        model.actions.readout.output.bias.zero_()
        assert process.prepare_call().births[0].last
        model.actions.readout.output.bias.fill_(-1)
        ordinary = process.prepare_call()
        assert not ordinary.births[0].last
        assert ordinary.decisions[0].next_level == pytest.approx(.25 ** 2)
    assert process.calls == [1] and process.levels == pytest.approx([.25])


def test_saturated_clock_keeps_a_strict_grid_through_the_machine_call_allowance():
    clock = LevelClock(3)
    with torch.no_grad():
        clock.readout.output.weight.zero_()
        clock.readout.output.bias.fill_(1e6)
        memory, scalars = torch.zeros(1, 3), torch.zeros(1, len(DECISION_SCALARS))
        current = torch.ones(1, dtype=torch.double)
        for remaining in range(320, 0, -1):
            successor = clock(memory, current, scalars, [remaining], [0])
            assert 0 < float(successor) < float(current)
            current = successor
