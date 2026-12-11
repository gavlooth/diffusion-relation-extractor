"""The forward corruption's probabilities, the clean events of partial labels, the placement of facts
on slots, and the gradient of every loss term on small cases."""

from dataclasses import replace
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.func import functional_call

from dre.circuit.evidence import ChainEvidence, Hidden, Point, TupleSet, Values
from dre.circuit.oracle import Toy
from dre.head.keep import GoldFact, KeepNetwork, keep_input_width
from dre.head.linker import LinkBatch, LinkMention, SameEntityLinker
from dre.testing.gradients import assert_gradients
from dre.train.corruption import draw_corruption, forward_extra_weight, forward_survivors, indexed_uniform
from dre.train.keep import KeepRecord, label_call, replay_keep_loss
from dre.train.loss import count_loss, event_loss, flow_update, role_pointer_loss
from dre.train.objective import covered_facts, linker_identities, linker_loss
from dre.train.targets import Fact, content_target, forward_target, placed_facts

from test_batch import document


def fact(label=1, subject=(Point(0, 0), Point(1, 0)), object_=(Point(1, 0), Point(1, 1)), canonical=((0, 1), (2, 3))):
    return Fact((0, 1, label), label, (subject,), (object_,), GoldFact(label, (canonical[0],), (canonical[1],)))


# ---- forward corruption ----------------------------------------------------------------------


def test_forward_corruption_hides_each_field_with_the_probability_its_noise_level_states():
    count, level = 20000, 0.3
    # A fact with lifetime τ ≥ t survives; each of its fields is then hidden with probability t/τ.
    lifetime = 0.8
    draws = [forward_survivors([1], [lifetime], level, seed=3, key=key)[0] for key in range(count)]
    for field in range(5):
        hidden = sum(not draw.revealed[field] for draw in draws) / count
        assert hidden == pytest.approx(level / lifetime, abs=0.015)
    # Over the lifetime's own uniform law: P(fact survives) = 1 − t, and
    # P(fact survives and the field is hidden) = ∫_t^1 t/τ dτ = −t ln t.
    survived, hidden = 0, [0] * 5
    for key in range(count):
        rows = forward_survivors([1], [indexed_uniform(3, key, channel=42)], level, 3, key)
        survived += len(rows)
        for row in rows:
            for field in range(5):
                hidden[field] += not row.revealed[field]
    assert survived / count == pytest.approx(1 - level, abs=0.015)
    for field in range(5):
        assert hidden[field] / count == pytest.approx(-level * math.log(level), abs=0.015)
    assert not forward_survivors([1], [0.2], level, 3, 0)


def test_survivors_are_the_source_ordered_prefix_and_the_drawn_level_is_uniform():
    documents = [document(text) for text in ("abcd", "efgh", "ijkl", "mnop")]
    levels = []
    for step in range(600):
        for occurrence, own in enumerate(documents):
            draw = draw_corruption(own, [1, 2, 3], seed=11, step=step, occurrence=occurrence, max_slots=2,
                                   soft_probability=0.8, own_probability=0.0)
            levels.append(draw.level)
            assert not draw.own and 0 < draw.level < 1
            assert list(draw.lifetimes) == sorted(draw.lifetimes, reverse=True)
            # Fact i survives exactly when its lifetime reaches the level: always a prefix.
            surviving = sum(lifetime >= draw.level for lifetime in draw.lifetimes)
            assert [survivor.fact for survivor in draw.survivors] == list(range(min(surviving, 2)))
            assert draw.overflow == (surviving > 2)
    for quantile in (0.25, 0.5, 0.75):
        assert sum(level < quantile for level in levels) / len(levels) == pytest.approx(quantile, abs=0.03)


def test_inverse_noise_weight_is_on_forward_hidden_survivor_fields_only():
    assert forward_extra_weight(0.5) == pytest.approx(1 / 0.5 - 1)
    # Below 1/e the exposure −t ln t of a hidden survivor field exceeds t.
    assert forward_extra_weight(0.1) == pytest.approx(1 / (-0.1 * math.log(0.1)) - 1)
    assert forward_extra_weight(0.0) == pytest.approx(99.0)  # S2 Table 5 inverse-mask floor 1e-2
    assert forward_extra_weight(0.1, own=True) == 0
    condition = ChainEvidence.hidden(2)
    target, fields, empties = content_target(condition, [0, None], [fact()], [], True, 0)
    assert (fields, empties) == (5, 1)
    projected, hidden = forward_target(condition, target, 1)
    assert hidden == 5
    # The newborn slot's EMPTY target is in T but not in the weighted projection B.
    assert target.fields[1][0] == Values((0,))
    assert isinstance(projected.fields[1][0], Hidden)


# ---- clean events ----------------------------------------------------------------------------


def test_a_partly_labelled_document_has_no_loss_for_facts_it_does_not_label():
    toy = Toy.random(7, slots=2, soft=False)
    condition = ChainEvidence.hidden(2)
    target, fields, empties = content_target(condition, [None, None], [], [], False, 0)
    assert fields == empties == 0
    assert toy.call().event_nll([target], [condition]).item() == pytest.approx(0, abs=1e-12)
    # One labelled fact on slot 0: slot 1 stays unknown, so changing its scores changes nothing ...
    labelled, _, _ = content_target(condition, [0, None], [fact()], [], False, 0)
    assert isinstance(labelled.fields[1][0], Hidden)
    # ... while a complete inventory tells slot 1 it is EMPTY.
    complete, _, _ = content_target(condition, [0, None], [fact()], [], True, 0)
    assert complete.fields[1][0] == Values((0,))
    assert toy.call().event_nll([complete], [condition]).item() > toy.call().event_nll([labelled], [condition]).item()
    # A known-false set is a loss of its own, without any labelled fact.
    absent = [TupleSet((1,), ((Point(0, 0), Point(1, 0)),), ((Point(1, 0), Point(1, 1)),))]
    checked, _, _ = content_target(condition, [None, None], [], absent, False, 0)
    assert toy.call().event_nll([checked], [condition]).item() > 0
    # No target variable means the event branch does not produce a loss.
    assert event_loss(toy.call(), [target], [condition], [None], [False]) is None


def test_placement_follows_the_shown_values_when_slots_are_permuted():
    first, second, third = fact(1), fact(2), fact(3, canonical=((4, 5), (6, 7)))
    facts = [first, second, third]
    showing_second, showing_third, hidden = [2, 0, 1, None, None], [None, 4, 5, None, None], [None] * 5
    held = [showing_second, hidden, showing_third]
    # A slot that shows values keeps the fact they agree with; the hidden slot takes the uncovered one.
    assert placed_facts(held, facts) == [1, 0, 2]
    for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0], [2, 1, 0]):
        placed = placed_facts([held[slot] for slot in order], facts)
        assert placed == [[1, 0, 2][slot] for slot in order]
    # Fully hidden slots take the facts in source order: the placement the likelihood depends on.
    assert placed_facts([hidden, hidden], facts) == [0, 1]
    # A slot holding values that agree with no fact comes after the hidden slots.
    assert placed_facts([[9, None, None, None, None], hidden], facts) == [1, 0]
    # A forward row: survivors hold their slots, newborn slots take the deleted facts in order.
    survivors = [SimpleNamespace(fact=0), SimpleNamespace(fact=1)]
    assert placed_facts([hidden, showing_second, hidden], facts, survivors) == [0, 1, 2]


def test_every_slot_not_closed_may_cover_a_fact_in_the_count_target():
    facts = [fact(1), fact(2)]
    hidden = [None] * 5
    assert covered_facts([hidden], facts, 0) == 1
    assert covered_facts([hidden, hidden, hidden], facts, 0) == 2
    assert covered_facts([[0, None, None, None, None], hidden], facts, 0) == 1  # a closed slot covers none
    assert covered_facts([[1, 0, 1, 2, 3], [1, 0, 1, 2, 3]], facts, 0) == 1  # a repeated fact is covered once
    assert covered_facts([[7, None, None, None, None]], facts, 0) == 0


# ---- gradients of the loss terms -------------------------------------------------------------


def test_event_and_forward_hidden_likelihoods_pass_gradient_checks():
    toy = Toy.random(23, slots=2, soft=True)
    call = toy.call()
    condition = [ChainEvidence.hidden(2)]
    target, _, _ = content_target(condition[0], [0, None], [fact()], [], True, 0)
    projected, _ = forward_target(condition[0], target, 1)

    def loss(relation, start, table, gates, soft):
        found = replace(call, potentials=[relation, start, *call.potentials[2:]], tables=[table, *call.tables[1:]],
                        gates=gates, soft=[soft, *call.soft[1:]])
        event = event_loss(found, [target], condition, [projected], [True])
        return torch.cat((event.content, event.forward_hidden))

    assert_gradients(loss, call.potentials[0], call.potentials[1], call.tables[0], call.gates, call.soft[0])


def test_flows_read_from_the_backward_pass_are_the_circuits_weighted_flows():
    toy = Toy.random(31, slots=2, soft=True)
    call = toy.call()
    condition = [ChainEvidence.hidden(2)]
    target, _, _ = content_target(condition[0], [0, None], [fact()], [], True, 0)
    projected, _ = forward_target(condition[0], target, 1)
    event = event_loss(call, [target], condition, [projected], [True])
    weight, documents = 3.0, 4
    ((event.content + weight * event.forward_hidden).sum() / documents).backward()
    update = flow_update(event, call, [True], [6], documents)
    positive, negative = call.flows([target], condition, [1.0])
    extra_positive, extra_negative = call.flows([projected], condition, [weight])
    reach = call.reach([ChainEvidence.hidden(2)], [1.0])
    for family in range(2):
        torch.testing.assert_close(update.positive[family], positive[family] + extra_positive[family], atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(update.negative[family], negative[family] + extra_negative[family], atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(update.reach[family], reach[family], atol=1e-12, rtol=1e-12)
        assert (update.positive[family] >= 0).all() and (update.negative[family] >= 0).all()
    assert (update.documents, update.targets) == (1, 6)


def test_missing_count_loss_gradients_and_unknown_rows():
    logits = torch.randn(2, 3, dtype=torch.double)
    assert_gradients(lambda value: count_loss(value.log_softmax(-1), [2, None]), logits)
    value = logits.requires_grad_()
    loss = count_loss(value.log_softmax(-1), [2, None])
    assert loss[1] == 0 and loss[0].item() == pytest.approx(-float(value.log_softmax(-1)[0, 2]))
    loss.sum().backward()
    assert torch.equal(value.grad[1], torch.zeros(3, dtype=torch.double))


def pointer_frame():
    torch.manual_seed(5)
    rows, slots, tokens, classes = 1, 2, 3, 2
    heads = SimpleNamespace(
        relation_log_potential=torch.zeros(rows, slots, 3, dtype=torch.double),
        endpoint_log_potential=[torch.randn(rows, slots, tokens + 1, dtype=torch.double) for _ in range(4)],
        byte_queries=torch.randn(4, rows, slots, classes, dtype=torch.double),
        byte_source=torch.randn(rows, tokens + 1, classes, dtype=torch.double))
    outside = torch.zeros(rows, tokens + 1, classes, dtype=torch.bool)
    outside[0, 0, 1] = outside[0, 3, 1] = True
    encoded = SimpleNamespace(boundary_alias_host=[[[0, -1], [1, 2], [3, 4], [5, -1]]], byte_outside=outside)
    state = SimpleNamespace(values=torch.full((rows, slots, 5), -1), supplied=torch.zeros(rows, slots, 5, dtype=torch.bool))
    return SimpleNamespace(heads=heads, encoded=encoded, state=state,
                           documents=[SimpleNamespace(row=0, first=0, slots=(0, 1))])


def pointer_fact():
    subjects = ((Point(0, 0), Point(1, 1)), (Point(1, 0), Point(2, 0)), (Point(1, 0), Point(2, 1)))
    objects = ((Point(2, 1), Point(2, 1)),)
    return Fact((0, 1, 1), 1, subjects, objects, GoldFact(1, ((0, 2), (1, 3), (1, 4)), ((4, 4),)))


def point_log_probability(frame, field, slot, point):
    heads = frame.heads
    token = heads.endpoint_log_potential[field][0, slot].log_softmax(-1)[point.token]
    logits = heads.byte_queries[field][0, slot] + heads.byte_source[0, point.token]
    return token + logits.masked_fill(frame.encoded.byte_outside[0, point.token], -torch.inf).log_softmax(-1)[point.byte]


def test_role_pointer_loss_sums_paired_aliases_and_passes_gradient_checks():
    frame, gold = pointer_frame(), pointer_fact()
    loss = role_pointer_loss(frame, [[gold]], [[None, 0]])
    subject = torch.stack([point_log_probability(frame, 0, 1, start) + point_log_probability(frame, 1, 1, end)
                           for start, end in gold.subjects]).logsumexp(0)
    object_ = point_log_probability(frame, 2, 1, gold.objects[0][0]) + point_log_probability(frame, 3, 1, gold.objects[0][1])
    assert loss.item() == pytest.approx(-(subject + object_).item(), abs=1e-12)
    # A supplied start is not scored: the aliases that agree with it are projected to their ends.
    frame.state.supplied[0, 1, 1], frame.state.values[0, 1, 1] = True, 1
    ends = torch.stack([point_log_probability(frame, 1, 1, Point(2, byte)) for byte in (0, 1)]).logsumexp(0)
    assert role_pointer_loss(frame, [[gold]], [[None, 0]]).item() == pytest.approx(-(ends + object_).item(), abs=1e-12)
    frame.state.supplied[0, 1, 1], frame.state.values[0, 1, 1] = False, -1

    def run(start, end, queries, source):
        heads = SimpleNamespace(**{**vars(frame.heads), "endpoint_log_potential": [start, end, *frame.heads.endpoint_log_potential[2:]],
                                   "byte_queries": queries, "byte_source": source})
        return role_pointer_loss(SimpleNamespace(**{**vars(frame), "heads": heads}), [[gold]], [[None, 0]])

    assert_gradients(run, frame.heads.endpoint_log_potential[0], frame.heads.endpoint_log_potential[1],
                     frame.heads.byte_queries, frame.heads.byte_source)


def linked_document():
    text = "abcdefgh"
    entities = [{"mentions": [{"start": start, "end": start + 2, "text": text[start:start + 2]}], "source_id": source}
                for start, source in ((0, "Q7"), (2, "http://www.wikidata.org/entity/Q7"), (4, "Q9"), (6, None))]
    record = {"source": "redfm", "language": "en", "id": "linked", "text": text, "entities": entities, "relations": []}
    return SimpleNamespace(record=record)


def test_linker_loss_is_the_documents_mean_over_mention_pairs_on_the_linkers_parameters_alone():
    own = linked_document()
    assert linker_identities(own.record) == [0, 0, 2, 3]
    assert linker_identities({"source": "redocred", "entities": own.record["entities"]}) == [0, 1, 2, 3]
    torch.manual_seed(3)
    linker = SameEntityLinker(4, hidden_width=3).double().eval()
    source = torch.randn(1, 8, 4, dtype=torch.double, requires_grad=True)
    offsets = [[(token, token + 1) for token in range(8)]]
    model = SimpleNamespace(same_entity_linker=linker)
    loss = linker_loss(model, SimpleNamespace(h_final=source), [own], offsets)
    mentions = [LinkMention.from_raw_span(0, 0, 0, own.record["text"], offsets[0], (start, start + 2)) for start in (0, 2, 4, 6)]
    pairs = LinkBatch.within_documents(mentions).pairs
    logits = linker(source.detach(), mentions, pairs)
    same = torch.tensor([float(pair == (0, 1)) for pair in pairs], dtype=torch.double)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, same)
    assert loss.shape == (1,) and loss.item() == pytest.approx(expected.item(), abs=1e-12)
    loss.sum().backward()
    assert source.grad is None
    assert all(parameter.grad is not None for parameter in linker.parameters())
    names = [name for name, _ in linker.named_parameters()]
    sizes = [parameter.numel() for parameter in linker.parameters()]

    def run(flat):
        values = {name: part.reshape_as(parameter) for (name, parameter), part
                  in zip(linker.named_parameters(), flat.split(sizes), strict=True)}
        proxy = SimpleNamespace(same_entity_linker=lambda *args: functional_call(linker, values, args))
        return linker_loss(proxy, SimpleNamespace(h_final=source), [own], offsets)

    assert len(names) == len(sizes)
    assert_gradients(run, torch.cat([parameter.detach().flatten() for parameter in linker.parameters()]))


class KeepReplay(nn.Module):
    def __init__(self, network, trajectories):
        super().__init__()
        self.network, self.trajectories = network, trajectories

    def forward(self):
        parts = replay_keep_loss(self.network, self.trajectories)
        return torch.stack([parts["keep_fields"], parts["keep_sets"], parts["keep"]])


def keep_record(slots, seed):
    generator = torch.Generator().manual_seed(seed)
    count = len(slots)
    prefixes = torch.zeros(count, 5, 5, dtype=torch.bool)
    prefixes[:, 0, 1] = True  # ranked: field 1, then field 0; later prefixes repeat the whole offered set
    prefixes[:, 1:, :2] = True
    checked = torch.zeros(count, 5, dtype=torch.bool)
    checked[:, :2] = True
    right = torch.zeros(count, 32, dtype=torch.double)
    right[:, 2] = 1  # field 1 alone is right, fields 0 and 1 together are not
    return KeepRecord(
        torch.tensor(slots), torch.randn(count, keep_input_width(1), generator=generator, dtype=torch.double),
        torch.tensor([[0.0, 1, 0, 0, 0]] * count, dtype=torch.double), torch.tensor([[1.0, 1, 0, 0, 0]] * count, dtype=torch.double),
        right, prefixes, checked, labelled=2 * count, has_sets=True)


def test_keep_field_and_set_losses_replay_slot_states_with_correct_gradients():
    torch.manual_seed(2)
    network = KeepNetwork(1, width=2, digest=2, scalar_width=2).double()
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.uniform_(-0.4, 0.4)
    # Two trajectories of different lengths; the second reads two slots, then one of them again.
    trajectories = [[keep_record([0], 1), keep_record([0], 2), keep_record([0], 3)],
                    [keep_record([0, 1], 4), keep_record([1], 5)], []]
    parts = replay_keep_loss(network, trajectories)
    assert parts["keep_labelled"] == 6 * 2
    # Trajectories never share a state: each alone gives its own part of the sums.
    alone = [replay_keep_loss(network, [calls]) for calls in trajectories[:2]]
    for name in ("keep_fields", "keep_sets", "keep"):
        torch.testing.assert_close(parts[name], alone[0][name] + alone[1][name])
    # A slot's second read starts from the state its first read left, not from the initial vector.
    assert not torch.allclose(replay_keep_loss(network, [trajectories[0][1:]])["keep_fields"],
                              alone[0]["keep_fields"] - replay_keep_loss(network, [trajectories[0][:1]])["keep_fields"],
                              rtol=1e-12, atol=1e-12)
    assert replay_keep_loss(network, [[]])["keep_labelled"] == 0
    replay = KeepReplay(network, trajectories)
    names = [name for name, _ in replay.named_parameters()]
    sizes = [parameter.numel() for parameter in replay.parameters()]

    def run(flat):
        values = {name: part.reshape_as(parameter) for name, parameter, part
                  in zip(names, replay.parameters(), flat.split(sizes), strict=True)}
        return functional_call(replay, values, ())

    assert_gradients(run, torch.cat([parameter.detach().flatten() for parameter in replay.parameters()]))


def test_keep_field_labels_without_a_checked_set_do_not_step_the_set_head():
    torch.manual_seed(2)
    network = KeepNetwork(1, width=2, digest=2, scalar_width=2).double()
    optimizer = torch.optim.AdamW(network.parameters(), weight_decay=.1)
    record = keep_record([0], 1)
    replay_keep_loss(network, [[record]])["keep"].backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    parameter = network.set_check_output.weight
    before = parameter.detach().clone()
    step = optimizer.state[parameter]["step"].clone()
    known = torch.tensor([[0., 1., 0., 0., 0.]], dtype=record.known.dtype)
    field_only = replace(record, known=known, checked=torch.zeros_like(record.checked), labelled=1, has_sets=False)
    replay_keep_loss(network, [[field_only]])["keep"].backward()
    assert network.decision_output.weight.grad is not None
    optimizer.step()
    torch.testing.assert_close(parameter, before, atol=0, rtol=0)
    torch.testing.assert_close(optimizer.state[parameter]["step"], step, atol=0, rtol=0)


def test_keep_labels_read_the_state_and_the_facts_not_the_decision():
    gold = GoldFact(1, ((2, 3), (4, 5)), ((6, 7),))
    held = [[None] * 5, [1, 2, 3, None, None], [None] * 5]
    inputs = torch.zeros(3, keep_input_width(1))
    prefixes = torch.zeros(3, 5, 5, dtype=torch.bool)
    checked = torch.zeros(3, 5, dtype=torch.bool)
    record = label_call(
        slots=torch.tensor([0, 1, 2]), inputs=inputs, held=held,
        drawn=[[1, 2, 5, 6, 7], [1, 2, 3, 6, 9], [0, 9, 9, 9, 9]],
        alone=[[-1.0, -2.0, -3.0, -4.0, -5.0], [None, None, None, -1.0, -1.0], [-0.5, None, None, None, None]],
        prefixes=prefixes, checked=checked,
        facts=[gold], no_relation=0)
    # Slot 0: start and end come from different aliases, so the largest right set leaves one of them out.
    assert record.labels[0].tolist() == [1, 1, 0, 1, 1] and record.known[0].tolist() == [1] * 5
    assert record.right[0, 0b11011] == 1 and record.right[0, 0b11111] == 0
    # Slot 1: the drawn object start is right, the drawn object end is not.
    assert record.labels[1].tolist() == [0, 0, 0, 1, 0] and record.known[1].tolist() == [0, 0, 0, 1, 1]
    # Slot 2 drew EMPTY: right, because the fact still fits on another open slot.
    assert record.labels[2].tolist() == [1, 0, 0, 0, 0] and record.right[2].all()
