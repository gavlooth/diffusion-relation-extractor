"""Gradients, Eq. (9) flows, packing and padding of the circuit, in 64-bit."""

import pytest
import torch

from dre.circuit.call import ChainCall
from dre.circuit.evidence import ChainEvidence, Point, Points, TupleSet, Values
from dre.circuit.oracle import Toy
from dre.testing.gradients import assert_gradients

from test_log_evidence import conditions


def batch(toys: list[Toy], slots: int) -> ChainCall:
    """Several toy documents as one call; past a document's count its last slot is repeated."""
    def pad(tensor, count):
        repeat = tensor[count - 1:count].expand(slots - count, *tensor.shape[1:])
        return torch.cat([tensor, repeat])

    calls = [toy.call() for toy in toys]
    counts = [toy.slots for toy in toys]
    cat = lambda pick: torch.cat([pick(call, count) for call, count in zip(calls, counts)])  # noqa: E731
    return ChainCall(
        counts=counts,
        potentials=[cat(lambda c, n, f=f: pad(c.potentials[f][0], n).unsqueeze(0)) for f in range(5)],
        tables=[cat(lambda c, n, f=f: c.tables[f]) for f in range(5)],
        gates=cat(lambda c, n: pad(c.gates[0], n).unsqueeze(0)),
        initial_gates=cat(lambda c, n: c.initial_gates),
        log_initial=calls[0].log_initial, log_transition=calls[0].log_transition, groups=calls[0].groups,
        no_relation=calls[0].no_relation,
        byte_query=torch.cat([torch.stack([pad(q[0], n) for q in c.byte_query]).unsqueeze(1) for c, n in zip(calls, counts)], 1),
        byte_source=cat(lambda c, n: c.byte_source), byte_outside=cat(lambda c, n: c.byte_outside),
        soft=None if calls[0].soft is None else [cat(lambda c, n, f=f: pad(c.soft[f][0], n).unsqueeze(0)) for f in range(5)],
        canonical=None if calls[0].canonical is None else torch.cat(
            [torch.stack([pad(x[0], n) for x in c.canonical]).unsqueeze(1) for c, n in zip(calls, counts)], 1),
        canonical_alias=None if calls[0].canonical_alias is None else cat(lambda c, n: c.canonical_alias),
    )


def shared_toys(soft=True):
    """Two documents (2 slots and 1 slot) with the same stored ω, as one call holds."""
    first = Toy.random(101, soft=soft)
    second = Toy.random(102, slots=1, soft=soft)
    second.log_initial, second.log_transition = first.log_initial, first.log_transition
    return first, second


def one_slot(evidence: ChainEvidence) -> ChainEvidence:
    out = evidence.copy()
    out.fields = out.fields[:1]
    out.slot_absent = out.slot_absent[:1]
    out.slot_endpoint_pairs = out.slot_endpoint_pairs[:1]
    return out


def test_documents_in_one_call_equal_the_documents_alone_and_padding_changes_nothing():
    first, second = shared_toys()
    evidence = [conditions(first)["supplied and negative"], one_slot(conditions(first)["revealed"])]
    call = batch([first, second], 2)
    together = call.log_evidence(evidence)
    alone = [first.call().log_evidence(evidence[:1]), second.call().log_evidence(evidence[1:])]
    assert torch.allclose(together, torch.cat(alone), atol=1e-12, rtol=0)
    call.potentials[0][1, 1] += 3.0
    call.gates[1, 1] -= 2.0
    call.soft[2][1, 1] += 1.0
    call.byte_query[:, 1, 1] += 0.5
    assert torch.allclose(call.log_evidence(evidence), together, atol=1e-12, rtol=0)


@pytest.mark.parametrize("name", ["revealed", "supplied and negative"])
def test_log_evidence_gradients_equal_numerical_differences(name):
    first, second = shared_toys()
    evidence = [conditions(first)[name], one_slot(conditions(first)["revealed"])]
    call = batch([first, second], 2)
    inputs = [*call.potentials, *call.tables, call.gates, call.initial_gates, *call.soft, call.byte_query,
              call.byte_source, call.canonical]

    def log_z(*values):
        values = list(values)
        found = ChainCall(**{**call.__dict__, "potentials": values[0:5], "tables": values[5:10], "gates": values[10],
                             "initial_gates": values[11], "soft": values[12:17], "byte_query": values[17],
                             "byte_source": values[18], "canonical": values[19]})
        return found.log_evidence(evidence)

    assert_gradients(log_z, *inputs)


def test_event_likelihood_gradient_is_the_derivative_except_at_revealed_potentials():
    """`event_nll` passes no gradient into the potentials and byte laws of fields revealed in the
    condition (S2 A.1, `chain_likelihood.rs:69`); every other gradient is the derivative."""
    toy = Toy.random(111, soft=True)
    condition = conditions(toy)["revealed"]
    target = ChainEvidence.hidden(2)
    target.fields[0][3] = Points((Point(1, 1),))
    target.fields[1][0] = Values((2,))
    call = toy.call()
    revealed = [(0, 0), (0, 1), (0, 2), (1, 3)]  # (slot, field) revealed in the condition
    potentials = [p.clone().requires_grad_() for p in call.potentials]
    query = call.byte_query.clone().requires_grad_()
    found = ChainCall(**{**call.__dict__, "potentials": potentials, "byte_query": query})
    found.event_nll([target], [condition]).sum().backward()
    for slot, field in revealed:
        assert torch.all(potentials[field].grad[0, slot] == 0)
        if field:
            assert torch.all(query.grad[field - 1, 0, slot] == 0)
    assert potentials[3].grad[0, 0].abs().sum() > 0

    def free(*values):
        tables, gates = list(values[:5]), values[5]
        return ChainCall(**{**call.__dict__, "tables": tables, "gates": gates}).event_nll([target], [condition])

    assert_gradients(free, *call.tables, call.gates)


def test_flows_are_the_expected_counts_of_enumeration():
    toy = Toy.random(121, soft=True)
    condition = conditions(toy)["negative"]
    target = ChainEvidence.hidden(2)
    target.fields[1][0] = Values((1,))
    weights = [0.7]
    positive, negative = toy.call().flows([target], [condition], weights)
    for flows, evidence in ((negative, condition), (positive, _joint(condition, target))):
        toy.flow_initial = torch.zeros(toy.states, dtype=torch.float64, requires_grad=True)
        toy.flow_transition = torch.zeros(5, toy.states, toy.states, dtype=torch.float64, requires_grad=True)
        mass = toy.joint(evidence, condition)[1].sum()
        initial, transition = torch.autograd.grad(weights[0] * torch.log(mass), (toy.flow_initial, toy.flow_transition))
        assert torch.allclose(flows[0], initial, atol=1e-12, rtol=0)
        assert torch.allclose(flows[1], transition, atol=1e-12, rtol=0)
        toy.flow_initial = toy.flow_transition = None


def _joint(condition, target):
    from dre.circuit.evidence import conjunction
    return conjunction(target, condition)


def test_tuple_exclusions_never_subtract_mass():
    """Excluding every positive fact of a slot leaves EMPTY alone (no negative or NaN mass)."""
    toy = Toy.random(131)
    every = [p for p in toy.points()]
    pairs = tuple((a, b) for a in every for b in every)
    evidence = ChainEvidence.hidden(2)
    evidence.slot_absent = [[TupleSet((1, 2), pairs, pairs)], []]
    log_z = toy.call().log_evidence([evidence]).item()
    assert abs(log_z - toy.log_mass(evidence, evidence)) < 1e-10


@pytest.mark.parametrize("workspace", [1, 1 << 30])
@pytest.mark.parametrize("name", ["supplied and negative", "slot pairs", "negative fixed ends"])
def test_recomputed_program_likelihood_and_gradients_equal_retained_parts(workspace, name):
    """Splitting document-slots across tiles preserves shared rows, empty arms and byte gradients."""
    first, second = shared_toys()
    call = batch([first, second], 2)
    tensors = []

    def attached(value):
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            tensor = value.detach().clone().requires_grad_()
            tensors.append(tensor)
            return tensor
        if isinstance(value, list):
            return [attached(part) for part in value]
        return value

    call = ChainCall(**{key: attached(value) for key, value in call.__dict__.items()})
    call.program_workspace_bytes = workspace
    condition = [conditions(first)[name], one_slot(conditions(second)["supplied and negative"])]
    target = [conditions(first)["revealed"], ChainEvidence.hidden(1)]
    from dre.circuit.evidence import conjunction
    joint = [conjunction(t, c) for t, c in zip(target, condition)]
    conditioned = call.conditioned(condition, fixed_without_gradient=True)
    transfer = call.transfer()
    norms = call.normalisers(transfer)

    def retained(event):
        inputs = call.inputs(event, conditioned, transfer, norms)
        return call.forward(inputs, transfer, norms).log_evidence

    expected = retained(condition) - retained(joint)
    actual = call.event_nll(target, condition)
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
    expected_grad = torch.autograd.grad(expected.sum(), tensors, retain_graph=True,
                                        allow_unused=True, materialize_grads=True)
    actual_grad = torch.autograd.grad(actual.sum(), tensors, allow_unused=True, materialize_grads=True)
    for actual, expected in zip(actual_grad, expected_grad):
        torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
