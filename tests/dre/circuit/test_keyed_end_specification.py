"""Specification, not a test of today's independent-row circuit.

Enumerate raw aliases and contract explicit latent states in float64. Once keyed
ends are built, use these masses and drawn-law probabilities as the reference
for the production likelihood, queries, sampler and gradients, then remove the
skip. The enumerator neither calls the circuit nor uses a band/suffix algorithm.
"""

from dataclasses import dataclass
from itertools import product
import math

import pytest
import torch

from dre.circuit.evidence import ChainEvidence, Hidden, Point, Points, TupleSet, Values, conjunction
from dre.circuit.oracle import INACTIVE, Toy

pytestmark = pytest.mark.skip(reason="H135 keyed end law is specified here but not built in Python")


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


def mass(model, event, condition):
    return model.joint(conjunction(event, condition), condition)[1].sum()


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
    m.tail[0] = math.log(3)
    m.intervals[0, 27] = math.log(2)
    # This prior is already in ψ and must disappear from both numerator and normaliser.
    m.end_prior[0, 28] = m.potentials[2][0, 28] = math.log(7)
    law = m.end_law(0, 0, Point(0, 1))
    assert Point(0, 0) not in law and Point(0, 1) not in law
    assert float((law[Point(28, 1)] / law[Point(28, 0)])[0]) == pytest.approx(3 / 2)
    torch.testing.assert_close(law[Point(27, 1)], law[Point(28, 0)])
    torch.testing.assert_close(law[Point(28, 1)], law[Point(29, 0)])
    torch.testing.assert_close(sum(law.values()), torch.ones(m.states, dtype=torch.float64))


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
    row = m.end_law(0, 0, m.aliases(0)[0])
    # d log P(byte=1 on token 1)/d query_byte_1 = (1 - 1/2) - (1/4) / (3/2).
    value = row[Point(1, 1)][0].log()
    byte, interval = torch.autograd.grad(value, (m.byte_query, m.intervals))
    assert byte[1, 0, 1].item() == pytest.approx(1 / 3)
    assert interval[0, 1].item() == pytest.approx(2 / 3)
    assert interval[0, 0].item() == pytest.approx(-2 / 3)
