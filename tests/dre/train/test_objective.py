"""Corruption probabilities, partial clean events and gradients of each training loss."""

from dataclasses import replace
import math
from types import SimpleNamespace

import pytest
import torch
from torch.func import functional_call

from dre.circuit.call import ChainCall
from dre.circuit.evidence import ChainEvidence, Hidden, Point, TupleSet, Values
from dre.circuit.oracle import Toy
from dre.head.keep import GoldFact, KeepNetwork, keep_input_width
from dre.testing.gradients import assert_gradients
from dre.train.corruption import forward_extra_weight, forward_survivors, indexed_uniform
from dre.train.keep import KeepRecord, replay_keep_loss
from dre.train.loss import count_loss, event_loss
from dre.train.optimizer import CircuitOptimizer, FlowUpdate, Schedule, neural_optimizer, parameter_kind, update_rows
from dre.train.targets import Fact, content_target, forward_target, placed_facts


def fact(label=1, subject=(Point(0, 0), Point(1, 0)), object_=(Point(1, 0), Point(1, 1))):
    return Fact((0, 1, label), label, (subject,), (object_,), GoldFact(label, ((0, 1),), ((2, 3),)))


def test_forward_corruption_frequencies_match_survival_and_field_noise():
    # Fix lifetime to distinguish the conditional field probability from whole-fact deletion.
    count, lifetime, level = 20000, .8, .3
    draws = [forward_survivors([1], [lifetime], level, seed=3, key=key)[0] for key in range(count)]
    for field in range(5):
        hidden = sum(not draw.revealed[field] for draw in draws) / count
        assert hidden == pytest.approx(level / lifetime, abs=.015)
    survived = []
    hidden = [0] * 5
    for key in range(count):
        lifetime = indexed_uniform(3, key, channel=42)
        rows = forward_survivors([1], [lifetime], level, 3, key)
        survived.append(bool(rows))
        for row in rows:
            for field in range(5):
                hidden[field] += not row.revealed[field]
    assert sum(survived) / count == pytest.approx(1 - level, abs=.015)
    for field in range(5):
        assert hidden[field] / count == pytest.approx(-level * math.log(level), abs=.015)
    assert not forward_survivors([1], [.2], .3, 3, 0)


def test_inverse_time_weight_never_scales_own_rows_or_newborn_fields():
    assert forward_extra_weight(.5) == 1
    assert forward_extra_weight(.1) == pytest.approx(1 / (-.1 * math.log(.1)) - 1)
    assert forward_extra_weight(0) == 99
    assert forward_extra_weight(.1, own=True) == 0
    condition = ChainEvidence.hidden(2)
    target, _, _ = content_target(condition, [0, None], [fact()], [], True, 0)
    projected, fields = forward_target(condition, target, 1)
    assert fields == 5
    assert isinstance(projected.fields[1][0], Hidden)
    assert target.fields[1][0] == Values((0,))


def test_partial_document_does_not_label_unknown_facts_or_empty_slots():
    toy = Toy.random(7, slots=2, soft=False)
    condition = ChainEvidence.hidden(2)
    target, fields, empties = content_target(condition, [None, None], [], [], False, 0)
    assert fields == empties == 0
    assert toy.call().event_nll([target], [condition]).item() == pytest.approx(0, abs=1e-12)
    parameter = toy.potentials[0].detach().clone().requires_grad_()
    call = toy.call()
    call.potentials[0] = parameter.unsqueeze(0)
    call.event_nll([target], [condition]).sum().backward()
    assert torch.equal(parameter.grad, torch.zeros_like(parameter))
    absent = [TupleSet((1,), ((Point(0, 0), Point(1, 0)),), ((Point(1, 0), Point(1, 1)),))]
    checked, _, _ = content_target(condition, [None, None], [], absent, False, 0)
    assert toy.call().event_nll([checked], [condition]).item() > 0


def test_showing_slot_placement_follows_fact_when_slots_are_permuted():
    facts = [fact(1), fact(2)]
    held = [[2, 0, 1, 2, 3], [1, 0, 1, 2, 3]]
    assert placed_facts(held, facts) == [1, 0]
    assert placed_facts(held[::-1], facts) == [0, 1]
    assert placed_facts([[None] * 5, [None] * 5], facts) == [0, 1]
    assert placed_facts([[9, None, None, None, None], [None] * 5], facts) == [1, 0]


def test_event_and_forward_hidden_losses_pass_gradient_checks():
    toy = Toy.random(23, slots=1, soft=False)
    call = toy.call()
    condition = [ChainEvidence.hidden(1)]
    target, _, _ = content_target(condition[0], [0], [fact()], [], False, 0)
    # No held fields: every leaf has the mathematical derivative.
    def loss(potential, tables):
        found = replace(call, potentials=[potential, *call.potentials[1:]], tables=[tables, *call.tables[1:]])
        return torch.cat(event_loss(found, [target], condition, [target], [2.], [True]))
    assert_gradients(loss, call.potentials[0], call.tables[0])


def test_missing_count_loss_gradients_and_unknown_rows():
    logits = torch.randn(2, 3, dtype=torch.double)
    assert_gradients(lambda x: count_loss(x.log_softmax(-1), [2, None]), logits)
    value = logits.requires_grad_()
    count_loss(value.log_softmax(-1), [2, None]).sum().backward()
    assert torch.equal(value.grad[1], torch.zeros(3, dtype=torch.double))


def test_keep_field_set_reopen_losses_replay_recurrent_states_with_correct_gradients():
    torch.manual_seed(2)
    network = KeepNetwork(1, width=1, digest=1, scalar_width=1).double()
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.uniform_(-.3, .3)
    record = KeepRecord(torch.tensor([0]), torch.randn(1, keep_input_width(1), dtype=torch.double),
                        torch.tensor([[1, 1, 0, 0, 0]], dtype=torch.bool),
                        torch.tensor([[1., 0, 0, 0, 0]], dtype=torch.double),
                        torch.tensor([[1., 1, 0, 0, 0]], dtype=torch.double),
                        torch.tensor([[1., 1, 0, 0] + [0.] * 28], dtype=torch.double),
                        torch.tensor([[[1, 0, 0, 0, 0], [1, 1, 0, 0, 0]]], dtype=torch.bool),
                        torch.ones(1, 5, dtype=torch.double), torch.ones(1, 5, dtype=torch.double))
    # Check the final layers and their recurrent input, with every loss separately visible.
    params = dict(network.named_parameters())
    names = ('initial', 'decision_output.weight', 'set_check_output.weight', 'reopen_output.weight')
    def losses(*values):
        changed = dict(zip(names, values))
        class Applied:
            initial = changed['initial']
            def __call__(self, *args):
                return functional_call(network, changed, args, strict=False)
            def check_sets(self, read, rows, masks):
                features = torch.cat((read.decided[rows], masks.to(read.decided.dtype)), -1)
                for name in ('set_check_first', 'set_check_second'):
                    features = torch.nn.functional.gelu(getattr(network, name)(features))
                return torch.nn.functional.linear(features, changed['set_check_output.weight'],
                                                   network.set_check_output.bias).squeeze(-1)
        parts = replay_keep_loss(Applied(), [[record, record]])
        return torch.stack([parts[name] for name in ('keep_fields', 'keep_sets', 'keep_reopen')])
    assert_gradients(losses, *(params[name] for name in names))


def settings():
    return {'schedule_start': 10, 'schedule_continuation': None, 'warmup_steps': 2,
            'learning_rate': .001, 'final_learning_rate_fraction': .1, 'soft_mask_learning_rate': .01,
            'weight_decay': .05, 'beta_1': .9, 'beta_2': .999, 'epsilon': 1e-8,
            'lngram_tables_reference_rule': False}


def test_learning_rate_schedule_and_continuation_preserve_the_old_curve_at_extension():
    schedule = Schedule(settings(), 30, 'Joint')
    assert schedule.network_rate(10) == .0005
    assert schedule.network_rate(11) == .001
    assert schedule.network_rate(12) == .001
    assert schedule.network_rate(30) == pytest.approx(.0001)
    assert schedule.constant_rate(.01, 11) == .01
    extended = Schedule({**settings(), 'schedule_continuation': [20, 30]}, 50, 'Joint')
    assert extended.network_rate(20) == schedule.network_rate(20)
    assert extended.network_rate(50) == schedule.network_rate(30)
    assert extended.circuit_step(50) == pytest.approx(.1)


def test_intrinsic_flow_update_keeps_unreachable_rows_and_matches_the_probability_equation():
    weights = torch.tensor([[.2, .8], [.4, .6]], dtype=torch.double).log()
    positive = torch.tensor([[.8, .2], [1., 0.]], dtype=torch.double)
    negative = torch.tensor([[.3, .7], [0., 1.]], dtype=torch.double)
    reach = torch.tensor([[.5], [0.]], dtype=torch.double)
    actual = update_rows(weights, positive, negative, reach, .2)
    proposal = weights[0].exp() * (weights[0].exp() * .5 + .2 * positive[0]) / (weights[0].exp() * .5 + .2 * negative[0])
    torch.testing.assert_close(actual[0].exp(), proposal / proposal.sum())
    assert torch.equal(actual[1], weights[1])


def test_circuit_accumulation_is_per_document_not_microbatch_and_resumes_pending_flows():
    circuit = SimpleNamespace(initial=torch.full((2,), -math.log(2)), transition=torch.full((5, 2, 2), -math.log(2)))
    schedule = Schedule(settings(), 30, 'Joint')
    optimizer = CircuitOptimizer(circuit, schedule)
    def update(documents, targets):
        p = torch.tensor([.8, .2]) * documents
        n = torch.tensor([.3, .7]) * documents
        edges = torch.ones(5, 2, 2) * documents
        return FlowUpdate((p, edges), (n, edges), (torch.ones(2) * documents, edges), documents, targets)
    assert not optimizer.accumulate(update(1, 100), 12)
    restored = CircuitOptimizer(circuit, schedule)
    restored.load_state_dict(optimizer.state_dict())
    assert restored.accumulate(update(3, 12700), 12)
    assert restored.steps == 1 and restored.pending is None
    # Σ F / D with bias-corrected first EMA equals one document's flow.
    torch.testing.assert_close(restored.momentum['positive'][0] / .1, torch.tensor([.8, .2]))
