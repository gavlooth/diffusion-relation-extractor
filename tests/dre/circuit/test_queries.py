"""Posterior laws, slot queries and draws equal exact enumeration, in 64-bit."""

import math

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from dre.circuit.draws import DocumentSample, per_document, sample
from dre.circuit.evidence import ChainEvidence, Point, Points, Values
from dre.circuit.oracle import INACTIVE, Toy
from dre.circuit.queries import (ProposalSource, SlotQuery, SlotRoleQuery, canonical_marginals, condition_pass,
                                 marginals, posterior, proposal_log_probabilities, role_slot_queries, slot_queries)

from test_gradients import batch, shared_toys
from test_log_evidence import conditions

TOLERANCE = 1e-10
NAMES = ["hidden", "revealed", "empty", "supplied", "negative", "negative fixed ends", "supplied and negative",
         "slot pairs"]


@pytest.mark.parametrize("soft", [False, True])
@pytest.mark.parametrize("name", NAMES)
def test_field_laws_equal_enumeration(soft, name):
    toy = Toy.random(31 + soft, soft=soft)
    condition = conditions(toy)[name]
    relation, aliases = toy.marginals(condition)
    law = posterior(condition_pass(toy.call(), [condition]))
    assert torch.allclose(law.log_relation[0].exp(), relation, atol=TOLERANCE, rtol=0)
    for field in range(4):
        assert torch.allclose(law.log_aliases[field][0].exp(), aliases[field], atol=TOLERANCE, rtol=0)
    found = marginals(toy.call(), [condition])
    total = found.relation[0].sum(-1)
    assert torch.allclose(total, torch.ones_like(total), atol=TOLERANCE, rtol=0)
    for endpoint in found.endpoints:
        total = endpoint[0].sum(-1)
        assert torch.allclose(total, torch.ones_like(total), atol=TOLERANCE, rtol=0)


def test_a_legal_value_keeps_its_log_mass_far_below_the_floating_range():
    toy = Toy.random(41)
    toy.potentials[1][0, 0] = -900.0  # P(subject start token 0) ~ e^-900, below 64-bit range
    law = posterior(condition_pass(toy.call(), [ChainEvidence.hidden(2)]))
    mass = law.log_aliases[0][0, 0, 0, 0].item()
    assert math.isfinite(mass) and -1000 < mass < -800


@pytest.mark.parametrize("name", ["hidden", "negative", "supplied"])
def test_slot_queries_equal_enumeration(name):
    toy = Toy.random(53, soft=True)
    condition = conditions(toy)[name]
    pass_ = condition_pass(toy.call(), [condition])
    a, b, none = Point(0, 0), Point(1, 0), Point(toy.tokens - 1, 0)
    queries = [
        SlotQuery(1, [Values((2,)), Points((a,)), Points((b, none)), *condition.fields[1][3:]], list(condition.fields[1])),
        SlotQuery(0, [Values((0,))] + [Values((toy.tokens,))] * 4, list(condition.fields[0])),
        SlotQuery(0, list(condition.fields[0]), [Values((1,))] + list(condition.fields[0][1:])),
    ]
    answers = slot_queries(pass_, [queries], [queries])
    for query, log_z, law in zip(queries, answers.log_evidence, answers.relation):
        evidence, own_condition = condition.copy(), condition.copy()
        evidence.fields[query.slot] = list(query.evidence)
        own_condition.fields[query.slot] = list(query.condition)
        # The query slot's soft evidence follows its own condition; the others follow the pass's.
        expected = toy.log_mass(evidence, _merged(condition, own_condition, query.slot))
        assert math.isfinite(expected)
        assert abs(log_z - expected) < TOLERANCE
        reference = _relation_law(toy, evidence, _merged(condition, own_condition, query.slot), query.slot)
        assert max(abs(x - y) for x, y in zip(law, reference)) < TOLERANCE
    assert abs(answers.log_condition[0] - toy.log_mass(condition, condition)) < TOLERANCE


def test_slot_queries_preserve_order_and_distinct_document_tables():
    first, second = shared_toys()
    condition = [ChainEvidence.hidden(2), ChainEvidence.hidden(1)]
    queries = [[SlotQuery(slot, [Values((label,)), *condition[d].fields[slot][1:]],
                          condition[d].fields[slot])
                for slot, label in slots] for d, slots in enumerate((((1, 2), (0, 1)), ((0, 2),)))]
    together = slot_queries(condition_pass(batch([first, second], 2), condition), queries, queries)
    apart = [slot_queries(condition_pass(toy.call(), [own]), [targets], [targets])
             for toy, own, targets in zip((first, second), condition, queries, strict=True)]
    torch.testing.assert_close(together.log_evidence, torch.cat([x.log_evidence for x in apart]),
                               atol=TOLERANCE, rtol=0)
    torch.testing.assert_close(together.relation, torch.cat([x.relation for x in apart]),
                               atol=TOLERANCE, rtol=0)


def test_picked_query_workspace_limits_dense_byte_laws_and_shares_tables():
    first, second = shared_toys()
    call = batch([first, second], 2)
    # Not enough memory to replicate even one set of tables in addition to the byte work.
    call.program_workspace_bytes = max(table[0].nbytes for table in call.tables)
    condition = [ChainEvidence.hidden(2), ChainEvidence.hidden(1)]
    queries = [[SlotQuery(slot, [Values((label,)), *condition[d].fields[slot][1:]],
                          condition[d].fields[slot])
                for slot, label in slots] for d, slots in enumerate((((1, 2), (0, 1)), ((0, 2),) * 3))]
    pass_ = condition_pass(call, condition)
    tables = {table.data_ptr() for table in call.tables}
    largest_copy = largest_byte_law = 0
    own_bytes = call.byte_source[0]
    sources = {x.untyped_storage().data_ptr() for x in (call.byte_source, call.byte_outside, call.canonical_alias)}

    class ObserveQueryStorage(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            nonlocal largest_copy, largest_byte_law
            result = func(*args, **(kwargs or {}))
            if func is torch.ops.aten.index_select.default and args[0].data_ptr() in tables:
                largest_copy = max(largest_copy, result.nbytes)
            if isinstance(result, torch.Tensor) and result.ndim == 4 and result.shape[-2:] == own_bytes.shape:
                storage = result.untyped_storage()
                if storage.data_ptr() not in sources:
                    largest_byte_law = max(largest_byte_law, storage.nbytes())
            return result

    with ObserveQueryStorage():
        together = slot_queries(pass_, queries, queries)
    assert largest_copy <= call.program_workspace_bytes
    assert largest_byte_law <= own_bytes.nbytes
    separate = [slot_queries(pass_, [*([[]] * d), [query]], [*([[]] * d), [query]])
                for d, row in enumerate(queries) for query in row]
    torch.testing.assert_close(together.log_evidence, torch.cat([x.log_evidence for x in separate]))
    torch.testing.assert_close(together.relation, torch.cat([x.relation for x in separate]))


def test_proposals_score_every_boundary_alias_and_empty_inactive_mass():
    toy = Toy.random(101, soft=True)
    toy.canonical_alias = torch.tensor([[0, -1], [0, 1], [2, -1]])
    source = ProposalSource(toy.canonical_alias.unsqueeze(0))
    empty, inactive = toy.no_relation, toy.tokens
    drawn = DocumentSample(1, [[1, 1, 1, 1, 1], [empty] + [inactive] * 4],
                           [[Point(1, 0)] * 4, [Point(inactive, 0)] * 4])
    ids = source.draws([drawn], 2, empty)
    law = posterior(condition_pass(toy.call(), [ChainEvidence.hidden(2)]))
    canonical = canonical_marginals(law, toy.canonical_alias.unsqueeze(0), 3, empty)
    scores = proposal_log_probabilities(law.log_relation, torch.stack(canonical.log_endpoints, -2), ids)
    for field in range(4):
        torch.testing.assert_close(scores[0, 0, field + 1], law.log_aliases[field][0, 0, :2, 0].logsumexp(0))
    torch.testing.assert_close(scores[0, 1], law.log_relation[0, 1, empty].expand_as(scores[0, 1]))
    events = source.events(0, ids[0, 0].tolist(), drawn.endpoints[0], inactive, False)
    assert events[1:] == [Points((Point(0, 0), Point(1, 0)))] * 4


@pytest.mark.parametrize("workspace", [1, 1 << 30])
def test_role_slot_queries_equal_enumeration_of_pair_unions(workspace):
    toy = Toy.random(61)
    condition = ChainEvidence.hidden(2)
    call = toy.call()
    call.program_workspace_bytes = workspace
    pass_ = condition_pass(call, [condition])
    a, b, c = Point(0, 0), Point(1, 0), Point(1, 1)
    targets = [SlotRoleQuery(1, 1, ([(a, b), (b, c)], [(c, c)])), SlotRoleQuery(0, 2, ([(a, a), (a, b)], [(b, b), (c, b)]))]
    answers = role_slot_queries(pass_, 0, targets, [])
    for target, log_z in zip(targets, answers.log_evidence):
        facts, masses = toy.joint(condition, condition)
        keep = torch.tensor([f[0] == target.relation and (f[1], f[2]) in target.pairs[0] and (f[3], f[4]) in target.pairs[1]
                             for f in facts[target.slot]])
        masses = masses[:, keep] if target.slot == 1 else masses[keep]
        assert abs(log_z - math.log(float(masses.sum()))) < TOLERANCE


def _merged(condition, own, slot):
    merged = condition.copy()
    merged.fields[slot] = list(own.fields[slot])
    return merged


def _relation_law(toy, evidence, condition, slot):
    facts, masses = toy.joint(evidence, condition)
    law = [0.0] * toy.relations
    slot_masses = masses.sum(1 - slot) if toy.slots == 2 else masses
    for fact, mass in zip(facts[slot], slot_masses / slot_masses.sum()):
        law[fact[0]] += float(mass)
    return law


@pytest.mark.parametrize("name", ["hidden", "revealed", "supplied and negative"])
def test_draws_follow_the_exact_law(name):
    """Every fact sequence's draw frequency matches its probability within 5 standard errors."""
    toy = Toy.random(71, soft=True, tokens=2, bytes_=2)
    condition = conditions(toy)[name] if name != "revealed" else _revealed_small(toy)
    pass_ = condition_pass(toy.call(), [condition])
    facts, probabilities = toy.law(condition)
    draws = 4000
    generator = torch.Generator().manual_seed(5)
    counts = {}
    for _ in range(draws):
        uniforms = torch.rand(per_document(2), generator=generator, dtype=torch.float64).tolist()
        drawn = sample(pass_, [uniforms])[0]
        key = tuple(_fact(toy, drawn, q) for q in range(2))
        counts[key] = counts.get(key, 0) + 1
    index = {key: i for i, key in enumerate(_keys(facts))}
    flat = probabilities.reshape(-1)
    assert set(counts) <= set(index)
    for key, i in index.items():
        p = float(flat[i])
        spread = math.sqrt(max(p * (1 - p), 1e-12) / draws)
        assert abs(counts.get(key, 0) / draws - p) < 5 * spread + 1e-3


def _revealed_small(toy):
    condition = ChainEvidence.hidden(2)
    condition.fields[0][0] = Values((1,))
    condition.fields[0][1] = Points((Point(0, 0),))
    return condition


def _fact(toy, drawn, q):
    fact = drawn.facts[q]
    if fact[1] == toy.tokens:
        return (fact[0], INACTIVE, INACTIVE, INACTIVE, INACTIVE)
    return (fact[0], *drawn.endpoints[q])


def _keys(facts):
    import itertools
    return list(itertools.product(*facts))
