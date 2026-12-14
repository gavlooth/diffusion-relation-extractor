"""Compare production keyed-end queries with exhaustive float64 raw-alias sums."""

from dataclasses import dataclass, replace
from itertools import product
import math
from random import Random

import pytest
import torch

from dre.circuit import queries
from dre.circuit.draws import per_document, sample
from dre.circuit.evidence import ChainEvidence, Hidden, Point, Points, TupleSet, Values, conjunction
from dre.circuit.oracle import INACTIVE, Toy
from dre.circuit.queries import condition_pass, keyed_posterior, posterior, relation_posterior
from dre.train.loss import event_loss

from test_gradients import batch


@dataclass
class KeyedToy(Toy):
    covers: tuple = ()
    intervals: torch.Tensor | None = None  # log correction before removing the end prior [I, W]
    end_prior: torch.Tensor | None = None  # the unary end prior already in the head [role, V]
    tail: torch.Tensor | None = None  # learned log weight beyond W [role]
    feedback_key: tuple = (None, None)  # None: no saved guess; NONE is a distinct start value

    @property
    def none(self):
        return Point(len(self.covers), 0)

    def key(self, point):
        return "NONE" if point == self.none else self.covers[point.token][0] + point.byte

    def key_id(self, point):
        return int(self.canonical_alias[point.token, point.byte])

    def aliases(self, key):
        return tuple(point for point in self.points() if self.key(point) == key)

    def starts(self):
        final = self.covers[-1][1]
        return [point for point in self.points() if self.key(point) != final]

    def start_leaf(self, slot, field, point):
        logits = torch.stack([self.potentials[field][slot, t] + self.tables[field][t]
                              for t in range(self.tokens)])
        start_tokens = {p.token for p in self.starts()}
        allowed = torch.tensor([t in start_tokens for t in range(self.tokens)])
        law = logits.masked_fill(~allowed[:, None], -torch.inf).softmax(0)
        offsets = [p.byte for p in self.starts() if p.token == point.token]
        projected = (self.byte_query[field - 1, slot] + self.byte_source[point.token])[offsets].softmax(0)
        return law[point.token] * projected[offsets.index(point.byte)]

    def end_weights(self, slot, role, start):
        field = 2 + 2 * role
        raw = self.key(start)
        if raw == "NONE":
            return {self.none: torch.ones(self.states, dtype=torch.float64)}
        first = next(t for t, (_, right) in enumerate(self.covers) if right > raw)
        weights = {}
        for point in self.points():
            if point == self.none or self.key(point) <= raw:
                continue
            token, offset = point
            last = token - (offset == 0)
            if last < first:
                continue
            d = last - first
            score = self.intervals[first, d] if d < self.intervals.shape[1] else self.tail[role]
            base = self.potentials[field][slot, token] + self.tables[field][token]
            weights[point] = (base + score - self.end_prior[role, token]).exp() * self.byte_law(field, slot, token)[offset]
        return weights

    def end_law(self, slot, role, start):
        weights = self.end_weights(slot, role, start)
        total = torch.stack(list(weights.values())).sum(0)
        return {point: mass / total for point, mass in weights.items()}

    def facts(self):
        pairs = [(start, end) for start in self.starts() for end in self.end_weights(0, 0, start)]
        yield (self.no_relation, INACTIVE, INACTIVE, INACTIVE, INACTIVE)
        for relation, subject, obj in product(range(1, self.relations), pairs, pairs):
            yield (relation, *subject, *obj)

    def emission(self, slot, fact):
        mass = self.leaf(slot, 0, fact[0])
        if fact[0] == self.no_relation:
            return mass
        for role, field in enumerate((1, 3)):
            start, end = fact[field:field + 2]
            p_end = self.end_law(slot, role, start)[end]
            p_start = self.start_leaf(slot, field, start)
            mass = mass * (self.transfer(slot, field) @ (p_start * (self.transfer(slot, field + 1) @ p_end)))
        return mass

    def soft_weight(self, slot, fact, condition):
        weight = torch.ones((), dtype=torch.float64)
        if fact[0] == self.no_relation:
            return weight
        for role, first in enumerate((1, 3)):
            fixed_start, end = condition.fields[slot][first:first + 2]
            held = {self.key(p) for p in fixed_start.points} if isinstance(fixed_start, Points) else set()
            if held and held == {self.feedback_key[role]} and isinstance(end, Hidden):
                point = fact[first + 1]
                boundary = self.canonical_alias[point.token, point.byte]
                weight = weight * self.canonical[first, slot, boundary].exp()
        return weight


def toy(tokens=2):
    base = Toy.random(73, slots=1, states=2, groups=1, relations=2, tokens=tokens + 1, bytes_=2)
    empty = torch.zeros
    covers = tuple((t, t + 1) for t in range(tokens))
    alias = torch.arange(tokens + 1)[:, None] + torch.arange(2)
    alias[-1] = torch.tensor([tokens + 1, -1])
    outside = alias < 0
    return KeyedToy(**(vars(base) | dict(
        covers=covers, intervals=empty(tokens, 28, dtype=torch.float64),
        end_prior=empty(2, tokens + 1, dtype=torch.float64), tail=empty(2, dtype=torch.float64),
        potentials=[torch.zeros_like(x) for x in base.potentials], tables=[torch.zeros_like(x) for x in base.tables],
        byte_query=torch.zeros_like(base.byte_query), byte_source=torch.zeros_like(base.byte_source),
        byte_outside=outside, canonical=empty(4, 1, tokens + 2, dtype=torch.float64), canonical_alias=alias,
    )))


def at(**fields):
    evidence = ChainEvidence.hidden(1)
    for name, value in fields.items():
        coordinate = ("relation", "subject_start", "subject_end", "object_start", "object_end").index(name)
        evidence.fields[0][coordinate] = Values((value,)) if coordinate == 0 else Points(tuple(value))
    return evidence


def keyed_call(*models):
    call = models[0].call() if len(models) == 1 else batch(list(models), models[0].slots)
    return replace(
        call,
        end_band=torch.stack([torch.nn.functional.pad(m.intervals, (0, 0, 0, 1)) for m in models]),
        end_prior=torch.stack([m.end_prior for m in models]),
        end_tail=models[0].tail,
        end_feedback_key=torch.tensor([[
            [-1 if k is None else m.key_id(m.none) if k == "NONE" else k for k in m.feedback_key]
        ] for m in models]),
    )


def mass(model, event, condition):
    joint = conjunction(event, condition)
    expected = model.joint(joint, condition)[1].sum()
    actual = keyed_call(model).log_evidence_under([joint], [condition])[0]
    torch.testing.assert_close(actual, expected.log(), atol=1e-10, rtol=0)
    return expected


def assert_posterior(model, condition, law, doc=0):
    relation, aliases = model.marginals(condition)
    torch.testing.assert_close(law.log_relation[doc].exp(), relation, atol=1e-10, rtol=0)
    torch.testing.assert_close(torch.stack([a[doc].exp() for a in law.log_aliases]), aliases,
                               atol=1e-10, rtol=0)


@pytest.mark.parametrize("remembered", [0, 1, None])
def test_training_selects_end_evidence_from_condition_not_the_target(remembered):
    m = toy()
    m.feedback_key = (remembered, None)
    m.canonical[1, 0, 1] = math.log(3)
    c = at(relation=1, object_start=(m.none,))
    t = at(subject_start=m.aliases(0), subject_end=m.aliases(1))
    b = at(subject_start=m.aliases(0))
    # The gold start picks an end row but cannot turn on its old soft hint.
    assert float(mass(m, t, c) / mass(m, c, c)) == pytest.approx(1 / 9)
    assert float(mass(m, b, c) / mass(m, c, c)) == pytest.approx(1 / 6)
    # The same start in C enables the hint only when the saved key is current.
    held = conjunction(b, c)
    call = keyed_call(m)
    for condition in (c, held):
        expected = -(mass(m, t, condition) / mass(m, condition, condition)).log()
        torch.testing.assert_close(call.event_nll([t], [condition])[0], expected, atol=1e-10, rtol=0)
        training = event_loss(call, [t], [condition], [b], [1])
        expected_forward = -(mass(m, b, condition) / mass(m, condition, condition)).log()
        torch.testing.assert_close(training.content[0], expected, atol=1e-10, rtol=0)
        torch.testing.assert_close(training.forward_hidden[0], expected_forward, atol=1e-10, rtol=0)
    assert float(mass(m, t, held) / mass(m, held, held)) == pytest.approx(6 / 7 if remembered == 0 else 2 / 3)
    # The tilt belongs in the numerator alone. Renormalising it would give a ratio of one.
    base = mass(m, held, c)
    assert float(mass(m, held, held) / base) == pytest.approx(7 / 3 if remembered == 0 else 1)


def test_boundary_aliases_share_key_but_distinct_keys_form_a_mixture():
    m = toy()
    c = at(relation=1, object_start=(m.none,))
    left, right = m.aliases(1)
    assert left != right
    for p, q in zip(m.end_law(0, 0, left).values(), m.end_law(0, 0, right).values(), strict=True):
        torch.testing.assert_close(p, q)
    one = at(subject_start=(left, right), subject_end=m.aliases(2))
    split = [at(subject_start=(start,), subject_end=m.aliases(2)) for start in (left, right)]
    torch.testing.assert_close(mass(m, one, c), sum(mass(m, alternative, c) for alternative in split))
    two = at(subject_start=(*m.aliases(0), left, right), subject_end=m.aliases(2))
    assert float(mass(m, two, c) / mass(m, c, c)) == pytest.approx(1 / 18 + 1 / 2)
    # A matched key enables the same evidence for either alias. A multiple-key start is undecided.
    m.feedback_key = (1, None)
    m.canonical[1, 0, 2] = math.log(5)
    for start in ((left,), (right,), (left, right), (*m.aliases(0), left, right)):
        event = conjunction(at(subject_start=start), c)
        ratio = mass(m, event, event) / mass(m, event, c)
        assert float(ratio) == pytest.approx(5 if len(start) < 3 else 1)


def test_supplied_pair_union_and_tuple_complement_use_disjoint_keyed_events():
    m = toy()
    c = at(object_start=(m.none,))
    pairs = (*product(m.aliases(0), m.aliases(1)), *product(m.aliases(1), m.aliases(2)))
    supplied = c.copy()
    supplied.set_slot_endpoint_pairs(0, 0, pairs)
    forbidden = c.copy()
    forbidden.absent = [TupleSet((1,), pairs, ((m.none, m.none),))]
    denominator = mass(m, c, c)
    torch.testing.assert_close(mass(m, supplied, c) + mass(m, forbidden, c), denominator)
    assert float(mass(m, supplied, c) / denominator) == pytest.approx(1 / 9 + 1 / 2)


def test_draw_law_conditions_the_end_state_on_the_start_value():
    m = toy()
    m.log_initial[:] = -math.log(2)
    m.log_transition[1:3] = torch.tensor([[0.9, 0.1], [0.1, 0.9]], dtype=torch.float64).log()
    m.tables[1][:] = torch.tensor([[2.0, -2.0], [-2.0, 2.0], [0.0, 0.0]], dtype=torch.float64)
    m.tables[2][:] = torch.tensor([[-2.0, 2.0], [1.0, -1.0], [0.0, 0.0]], dtype=torch.float64)
    c = at(relation=1, object_start=(m.none,))
    p = m.aliases(0)[0]
    start = at(subject_start=(p,))
    prefix = (m.initial_law() @ m.transfer(0, 1)) * m.start_leaf(0, 1, p)
    end_states = (prefix / prefix.sum()) @ m.transfer(0, 2)
    unconditioned_states = m.initial_law() @ m.transfer(0, 1) @ m.transfer(0, 2)
    expected = m.end_law(0, 0, p)
    assert abs(float((end_states - unconditioned_states) @ expected[Point(1, 1)])) > 1e-3
    for end, row in expected.items():
        event = conjunction(start, at(subject_end=(end,)))
        torch.testing.assert_close(mass(m, event, c) / mass(m, start, c), end_states @ row)
    call = keyed_call(m)
    for condition in (c, conjunction(start, c)):
        assert_posterior(m, condition, posterior(condition_pass(call, [condition])))
    # One conditional law is not the marginal required by a marginal-entropy consumer.
    end = at(subject_end=m.aliases(2))
    assert not torch.isclose(mass(m, end, c) / mass(m, c, c), end_states @ expected[Point(1, 1)])


def test_wide_tail_and_start_token_byte_cut_are_exact():
    m = toy(tokens=30)
    # Permit the start in the middle of token 0. Its first two bytes cannot end the span.
    m.covers = ((0, 2),) + tuple((t + 1, t + 2) for t in range(1, 30))
    m.byte_source = torch.nn.functional.pad(m.byte_source, (0, 1))
    m.byte_query = torch.nn.functional.pad(m.byte_query, (0, 1))
    m.byte_outside = torch.nn.functional.pad(m.byte_outside, (0, 1), value=True)
    m.byte_outside[0, 2] = False
    none_key = m.covers[-1][1] + 1
    m.canonical_alias = torch.full_like(m.byte_outside, -1, dtype=torch.long)
    for point in m.points():
        m.canonical_alias[point.token, point.byte] = none_key if point == m.none else m.key(point)
    m.canonical = torch.zeros(4, 1, none_key + 1, dtype=torch.float64)
    m.tail[0] = math.log(3)
    m.intervals[0, 27] = math.log(2)
    # This prior is already in ψ and must disappear from both numerator and normaliser.
    m.end_prior[0, 28] = m.potentials[2][0, 28] = math.log(7)
    m.tail.requires_grad_()
    law = m.end_law(0, 0, Point(0, 1))
    assert Point(0, 0) not in law and Point(0, 1) not in law
    assert float((law[Point(28, 1)] / law[Point(28, 0)])[0].detach()) == pytest.approx(3 / 2)
    torch.testing.assert_close(law[Point(27, 1)], law[Point(28, 0)])
    torch.testing.assert_close(law[Point(28, 1)], law[Point(29, 0)])
    torch.testing.assert_close(sum(law.values()), torch.ones(m.states, dtype=torch.float64))
    c = at(relation=1, subject_start=(Point(0, 1),), object_start=(m.none,))
    call = keyed_call(m)
    pass_ = condition_pass(call, [c])
    expected = torch.zeros_like(m.byte_source)
    prefix = (m.initial_law() @ m.transfer(0, 1)) * m.start_leaf(0, 1, Point(0, 1))
    states = (prefix / prefix.sum()) @ m.transfer(0, 2)
    for point, row in law.items():
        expected[point.token, point.byte] = states @ row
    torch.testing.assert_close(posterior(pass_).log_aliases[1][0, 0].exp(), expected, atol=1e-10, rtol=0)
    for end in (Point(0, 0), Point(0, 1), Point(0, 2), Point(28, 0), Point(28, 1), Point(29, 0)):
        target = at(subject_end=(end,))
        torch.testing.assert_close(call.event_nll([target], [c])[0], -expected[end.token, end.byte].log(),
                                   atol=1e-10, rtol=0)
    actual = call.event_nll([at(subject_end=(Point(28, 1),))], [c])[0]
    found, = torch.autograd.grad(actual, m.tail)
    wanted, = torch.autograd.grad(-expected[28, 1].log(), m.tail)
    torch.testing.assert_close(found, wanted, atol=1e-10, rtol=0)


def test_many_key_suffix_excludes_older_bytes_in_overlapping_raw_covers():
    m = toy(tokens=6)
    m.covers = ((0, 2), (0, 2), (0, 3), (3, 4), (4, 5), (5, 6))
    m.intervals = m.intervals[:, :1].clone().requires_grad_()
    m.tail = torch.tensor([.7, -.1], dtype=torch.float64, requires_grad=True)
    m.byte_source = torch.nn.functional.pad(m.byte_source, (0, 2))
    m.byte_query = torch.nn.functional.pad(m.byte_query, (0, 2)).requires_grad_()
    m.canonical_alias = torch.full((m.tokens, 4), -1)
    for token, (first, last) in enumerate(m.covers):
        m.canonical_alias[token, :last - first + 1] = torch.arange(first, last + 1)
    m.canonical_alias[-1, 0] = 7
    m.byte_outside = m.canonical_alias < 0
    m.canonical = torch.zeros(4, 1, 8, dtype=torch.float64)
    condition = at(relation=1, object_start=(m.none,))
    event = at(subject_end=m.aliases(5))
    expected = -(m.joint(conjunction(event, condition), condition)[1].sum() /
                 m.joint(condition, condition)[1].sum()).log()
    actual = keyed_call(m).event_nll([event], [condition])[0]
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=0)
    inputs = m.intervals, m.tail, m.byte_query
    for found, wanted in zip(torch.autograd.grad(actual, inputs), torch.autograd.grad(expected, inputs), strict=True):
        torch.testing.assert_close(found, wanted, atol=1e-10, rtol=0)


def test_final_boundary_is_end_only_and_none_is_not_empty():
    m = toy()
    c = ChainEvidence.hidden(1)
    final = m.aliases(2)
    assert float(mass(m, at(subject_start=final), c)) == 0
    assert float(mass(m, at(subject_end=final), c)) > 0
    assert tuple(m.end_law(0, 0, m.none)) == (m.none,)
    no_span = at(subject_start=(m.none,), subject_end=(m.none,))
    empty = at(relation=0)
    assert float(mass(m, conjunction(no_span, empty), c)) == 0
    assert float(mass(m, no_span, c)) == pytest.approx(1 / 6)
    assert float(mass(m, empty, c)) == pytest.approx(1 / 2)
    assert float(mass(m, c, c)) == pytest.approx(1)


def test_keyed_normaliser_differentiates_the_original_byte_weights():
    m = toy()
    m.byte_query.requires_grad_()
    m.intervals.requires_grad_()
    m.tables[2].requires_grad_()
    m.end_prior.requires_grad_()
    row = m.end_law(0, 0, m.aliases(0)[0])
    # d log P(byte=1 on token 1)/d query_byte_1 = (1 - 1/2) - (1/4) / (3/2).
    value = row[Point(1, 1)][0].log()
    byte, interval = torch.autograd.grad(value, (m.byte_query, m.intervals))
    assert byte[1, 0, 1].item() == pytest.approx(1 / 3)
    assert interval[0, 1].item() == pytest.approx(2 / 3)
    assert interval[0, 0].item() == pytest.approx(-2 / 3)

    c = at(relation=1, subject_start=m.aliases(0), object_start=(m.none,))
    target = at(subject_end=(Point(1, 1),))
    joint = conjunction(target, c)
    inputs = (m.byte_query, m.intervals, m.tables[2], m.end_prior)
    expected = -(m.joint(joint, c)[1].sum() / m.joint(c, c)[1].sum()).log()
    actual = keyed_call(m).event_nll([target], [c])[0]
    for found, wanted in zip(torch.autograd.grad(actual, inputs), torch.autograd.grad(expected, inputs), strict=True):
        torch.testing.assert_close(found, wanted, atol=1e-10, rtol=0)


@pytest.mark.parametrize("restricted", [False, True])
def test_draws_match_the_joint_start_end_law(restricted):
    m = toy()
    m.tables[1][:] = torch.tensor([[2., -2.], [-2., 2.], [0., 0.]], dtype=torch.float64)
    m.tables[2][:] = -m.tables[1]
    m.log_transition[2] = torch.tensor([[0.95, 0.05], [0.05, 0.95]], dtype=torch.float64).log()
    c = at(relation=1, object_start=(m.none,))
    if restricted:
        c.set_slot_endpoint_pairs(0, 0, (*product(m.aliases(0), m.aliases(1)),
                                         *product(m.aliases(1), m.aliases(2))))
    facts, probabilities = m.law(c)
    expected = dict(zip(facts[0], probabilities.tolist(), strict=True))
    observed = dict.fromkeys(expected, 0)
    pass_ = condition_pass(keyed_call(m), [c])
    rng = Random(82)
    draws = 1024
    for _ in range(draws):
        result, = sample(pass_, [[rng.random() for _ in range(per_document(m.slots))]])
        fact = (result.facts[0][0], *result.endpoints[0])
        assert fact in expected
        observed[fact] += 1
    for fact, probability in expected.items():
        # Six binomial standard deviations, plus one count for integer rounding.
        assert abs(observed[fact] - draws * probability) <= 1 + 6 * math.sqrt(draws * probability * (1 - probability))


def test_feedback_and_prior_are_selected_by_document_and_role():
    first, second = toy(), toy()
    first.feedback_key, second.feedback_key = (0, None), (None, 0)
    first.canonical[1, 0, 1] = math.log(5)
    first.canonical[3, 0, 1] = math.log(7)
    second.canonical.copy_(first.canonical)
    second.canonical[3, 0, 1] = math.log(3)
    second.end_prior[1, 1] = math.log(4)
    conditions = [at(relation=1, subject_start=m.aliases(0), object_start=m.aliases(key))
                  for m, key in ((first, 1), (second, 0))]
    targets = [at(subject_end=m.aliases(1), object_end=m.aliases(2)) for m in (first, second)]
    call = keyed_call(first, second)
    law = posterior(condition_pass(call, conditions))
    expected = []
    for doc, (m, target, condition) in enumerate(zip((first, second), targets, conditions, strict=True)):
        assert_posterior(m, condition, law, doc)
        expected.append(-(mass(m, target, condition) / mass(m, condition, condition)).log())
    torch.testing.assert_close(call.event_nll(targets, conditions), torch.stack(expected), atol=1e-10, rtol=0)


def test_count_relation_is_reused_by_keyed_feedback_on_its_own_pass(monkeypatch):
    first, second = toy(), toy()
    second.potentials[0][0, 1] = 1.
    conditions = [ChainEvidence.hidden(1), ChainEvidence.hidden(1)]
    conditions[1].set_slot_endpoint_pairs(0, 0, (*product(second.aliases(0), second.aliases(1)),
                                                *product(second.aliases(1), second.aliases(2))))
    call = keyed_call(first, second)
    parameters = call.potentials[0].requires_grad_()
    targets = [at(relation=1), at(relation=1)]
    loss_before = call.event_nll(targets, conditions)
    gradient_before, = torch.autograd.grad(loss_before.sum(), parameters)
    assert gradient_before.abs().any()

    control_generator = torch.Generator().manual_seed(7)
    reference = keyed_posterior(condition_pass(call, conditions), generator=control_generator)
    prepared = condition_pass(call, conditions)
    relation_bank = prepared.conditioned.banks[0]
    original_rows = queries._token_rows
    original_entries = queries._add_entries
    relation_calls = []

    def token_rows(bank, *args):
        if bank is relation_bank:
            relation_calls.append('tokens')
        return original_rows(bank, *args)

    def add_entries(call, laws, bank, *args):
        if bank is relation_bank:
            relation_calls.append('program')
        return original_entries(call, laws, bank, *args)

    monkeypatch.setattr(queries, '_token_rows', token_rows)
    monkeypatch.setattr(queries, '_add_entries', add_entries)
    count_relation = relation_posterior(prepared)
    assert set(relation_calls) == {'tokens', 'program'}
    count_queries = list(relation_calls)
    assert not count_relation.requires_grad and count_relation.grad_fn is None
    generator = torch.Generator().manual_seed(7)
    feedback = keyed_posterior(prepared, generator=generator)
    assert feedback.log_relation is count_relation
    assert prepared._count_relation is None
    assert relation_calls == count_queries
    for actual, expected in zip((feedback.log_evidence, feedback.log_relation, *feedback.log_aliases,
                                 feedback.end_key, feedback.end_estimated),
                                (reference.log_evidence, reference.log_relation, *reference.log_aliases,
                                 reference.end_key, reference.end_estimated), strict=True):
        assert torch.equal(actual, expected)
    assert torch.equal(generator.get_state(), control_generator.get_state())
    loss_after = call.event_nll(targets, conditions)
    gradient_after, = torch.autograd.grad(loss_after.sum(), parameters)
    assert torch.equal(loss_after, loss_before)
    assert torch.equal(gradient_after, gradient_before)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_keyed_draws_equal_cpu_draws_for_the_same_uniforms():
    from test_draw_batching import on_device

    generator = torch.Generator().manual_seed(5)
    first, second = toy(tokens=3), toy(tokens=3)
    for m in (first, second):
        for table in m.tables[1:]:
            table.copy_(torch.randn(table.shape, generator=generator, dtype=torch.float64))
        m.log_transition.copy_(torch.randn(m.log_transition.shape, generator=generator,
                                           dtype=torch.float64).log_softmax(-1))
    # A saved start guess tilts the end only while that start is held and the end is hidden.
    first.feedback_key = (0, None)
    first.canonical[1, 0, 1] = math.log(5)
    free = at(relation=1, object_start=(first.none,))
    # The end is drawn from the law conditioned on the held start and the end state after it (D11).
    held_start = at(subject_start=first.aliases(0), object_start=(first.none,))
    restricted = free.copy()
    restricted.set_slot_endpoint_pairs(0, 0, (*product(first.aliases(0), first.aliases(1)),
                                              *product(first.aliases(1), first.aliases(2))))
    call = keyed_call(first, second)
    on_cuda = on_device(call, "cuda")
    rng = Random(91)
    for conditions in ([free, held_start], [held_start, restricted], [restricted, free]):
        expected, actual = condition_pass(call, conditions), condition_pass(on_cuda, conditions)
        subject_pairs = set()
        for _ in range(32):
            streams = [[rng.random() for _ in range(per_document(first.slots))] for _ in conditions]
            drawn = sample(expected, streams)
            assert sample(actual, streams) == drawn
            subject_pairs.update(tuple(document.endpoints[0][:2]) for document in drawn)
        assert len(subject_pairs) > 2


def test_keyed_end_plain_neutral_preserves_impossible_states_and_points_ignores_negatives():
    from dre.circuit.keyed_end import PLAIN, _points

    assert _points(("values", (-1, 0, 2)), tokens=2, classes=2) == ((0, 0), (0, 1))
    m = toy()
    # Active tilt with mismatched feedback_key while held start is the final boundary (normaliser -inf).
    m.feedback_key = (0, None)
    m.canonical[1, 0, 1] = math.log(5)
    condition = at(relation=1, subject_start=m.aliases(2), object_start=(m.none,))
    call = keyed_call(m)
    keyed = call.conditioned([condition]).keyed
    # Key 2 is the final boundary of toy() (no end alias > 2 exists, so its normaliser is -inf).
    mass = keyed.leaves([(0, 0, 0, 2, PLAIN)])
    assert mass.isneginf().all()
    assert keyed.aliases([], torch.empty(0, m.states, dtype=torch.float64)).shape == (0, m.tokens, m.bytes)


def test_keyed_end_sparse_tiling_matches_untiled_values_and_gradients():
    m = toy()
    m.byte_query.requires_grad_()
    m.intervals.requires_grad_()
    m.tables[2].requires_grad_()
    c = at(relation=1, subject_start=m.aliases(0), object_start=(m.none,))
    target = at(subject_end=Values((0, 1)))
    inputs = (m.byte_query, m.intervals, m.tables[2])
    untiled = keyed_call(m)
    untiled_loss = untiled.event_nll([target], [c])[0]
    untiled_grads = torch.autograd.grad(untiled_loss, inputs)
    tiled = keyed_call(m)
    tiled.program_workspace_bytes = 1  # forces 1 point per checkpointed sparse chunk
    tiled_loss = tiled.event_nll([target], [c])[0]
    tiled_grads = torch.autograd.grad(tiled_loss, inputs)
    torch.testing.assert_close(tiled_loss, untiled_loss, atol=1e-12, rtol=0)
    for found, wanted in zip(tiled_grads, untiled_grads, strict=True):
        torch.testing.assert_close(found, wanted, atol=1e-12, rtol=0)
