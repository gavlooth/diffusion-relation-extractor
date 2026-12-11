"""Optimized draws retain the scalar stream, alias choices and evidence laws."""

from collections import OrderedDict
from dataclasses import fields, replace

import pytest
import torch

import draw_oracle
import query_oracle
from dre.circuit import graph_sweep
from dre.circuit.draws import _draw_values, categorical, per_document, sample
from dre.circuit.evidence import ChainEvidence, Point, Points, Values
from dre.circuit.oracle import Toy
from dre.circuit.queries import ProposalSource, SlotQuery, _sweep, canonical_marginals, condition_pass, posterior, slot_queries
from test_log_evidence import conditions


@pytest.fixture(params=[
    "cpu", pytest.param("cuda", marks=[pytest.mark.gpu,
                                       pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]),
])
def device(request):
    return request.param


def on_device(call, device):
    tensors = {}
    for field in fields(call):
        value = getattr(call, field.name)
        if isinstance(value, torch.Tensor):
            tensors[field.name] = value.to(device)
        if isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
            tensors[field.name] = [v.to(device) for v in value]
    return replace(call, **tensors)


def batch_call(seed, dtype, soft=True, **shape):
    toy = Toy.random(seed, soft=soft, **shape)
    call = toy.call()
    changes = {}
    for field in fields(call):
        value = getattr(call, field.name)
        if isinstance(value, torch.Tensor):
            value = value.to(dtype) if value.is_floating_point() else value
            if field.name in ('gates', 'initial_gates', 'byte_source', 'byte_outside', 'canonical_alias'):
                value = torch.cat([value] * 3, 0)
            elif field.name in ('byte_query', 'canonical'):
                value = torch.cat([value] * 3, 1)
            changes[field.name] = value
        elif isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
            changes[field.name] = [torch.cat([v.to(dtype)] * 3, 0) if field.name in ('potentials', 'soft') else v.to(dtype) for v in value]
    return toy, replace(call, counts=[toy.slots, toy.slots - 1, 0], **changes)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_detached_cuda_sweep_preserves_messages_when_graph_is_reused(dtype, monkeypatch):
    graphs = OrderedDict()
    monkeypatch.setattr(graph_sweep, "_cache", graphs)

    def inputs(seed, slots):
        _, call = batch_call(seed, dtype, slots=slots, states=64, groups=8)
        call = on_device(call, "cuda")
        evidence = [ChainEvidence.hidden(count) for count in call.counts]
        start = call.initial_gates.new_zeros(3, call.states)
        end = start.clone()
        start[1] = -torch.inf
        end[2, 1] = torch.nan
        transfer = call.transfer()
        gated = transfer.gated(call.gates)
        conditioned = call.conditioned(evidence)
        leaves = call.inputs(evidence, conditioned, transfer, gated)
        return call, evidence, evidence, conditioned, transfer, gated, leaves, (start, end)

    def messages(sweep):
        return (sweep.entry, sweep.after, sweep.outside_scale, sweep.forward.log_evidence, sweep.forward.out,
                sweep.forward.shifts)

    first, next_call = inputs(180, 19), inputs(181, 14)
    eager = _sweep(*first), _sweep(*next_call)
    with torch.inference_mode():
        previous = _sweep(*first)
    assert len(graphs) == 1
    cached = next(iter(graphs.values()))
    current = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(current)
    with torch.cuda.stream(stream), torch.no_grad():
        latest = _sweep(*next_call)
    current.wait_stream(stream)
    assert list(graphs.values()) == [cached]
    torch.testing.assert_close(tuple(map(messages, (previous, latest))), tuple(map(messages, eager)),
                               rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("offset", [-2048., -float(2**27)])
def test_common_boundary_offsets_preserve_laws_and_replacement_odds(device, offset):
    _, call = batch_call(19, torch.float32)
    call = on_device(call.document(0), device)
    hidden = ChainEvidence.hidden(2)
    targets = [SlotQuery(q, [Values((1,)), *hidden.fields[q][1:]], hidden.fields[q]) for q in (0, 1)]
    start = call.initial_gates.new_zeros((1, call.states))
    expected = condition_pass(call, [hidden], boundary=(start, start))
    shifted = condition_pass(call, [hidden], boundary=(start + offset, start + offset))
    expected_law, shifted_law = posterior(expected), posterior(shifted)
    for actual, baseline in zip((shifted_law.log_relation, *shifted_law.log_aliases),
                                (expected_law.log_relation, *expected_law.log_aliases), strict=True):
        torch.testing.assert_close(actual, baseline, atol=3e-6, rtol=0)
    baseline, actual = [slot_queries(p, [targets], [targets]) for p in (expected, shifted)]
    torch.testing.assert_close(actual.relation, baseline.relation, atol=3e-6, rtol=0)
    torch.testing.assert_close(actual.log_evidence - actual.log_condition,
                               baseline.log_evidence - baseline.log_condition, atol=3e-6, rtol=0)
    torch.testing.assert_close(actual.log_condition - 2 * offset, baseline.log_condition, atol=3e-6, rtol=0)


def test_invalid_root_evidence_is_not_an_impossible_event(device):
    _, call = batch_call(21, torch.float32)
    call = on_device(call.document(0), device)
    condition = [ChainEvidence.hidden(2)]
    initial = call.initial_gates.new_zeros((1, call.states))
    initial[0, 0] = torch.nan
    pass_ = condition_pass(call, condition, boundary=(initial, torch.zeros_like(initial)))
    assert torch.isnan(pass_.forward.log_evidence).all()

    impossible = condition_pass(replace(call, initial_gates=torch.full_like(call.initial_gates, -torch.inf)), condition)
    assert torch.isneginf(impossible.forward.log_evidence).all()
    with pytest.raises(ValueError):
        canonical_marginals(posterior(pass_), None, 0, call.no_relation)


def test_gate_row_offsets_preserve_chain_laws_and_draws(device):
    _, call = batch_call(157, torch.float32, states=2, groups=2)
    call = on_device(call.document(0), device)
    low = torch.zeros_like(call.gates)
    low[..., 0, 1] = -torch.inf
    high = low + low.new_tensor([2**27, -2**27]).reshape(1, 1, 1, 2, 1)
    condition = [ChainEvidence.hidden(2)]
    reference, shifted = [condition_pass(replace(call, gates=gates), condition) for gates in (low, high)]
    expected, actual = [posterior(p) for p in (reference, shifted)]
    torch.testing.assert_close(actual.log_evidence, expected.log_evidence, atol=2e-6, rtol=0)
    for x, y in zip([actual.log_relation, *actual.log_aliases], [expected.log_relation, *expected.log_aliases]):
        torch.testing.assert_close(x, y, atol=2e-6, rtol=0)
    for seed in range(3):
        u = torch.rand(per_document(2), generator=torch.Generator().manual_seed(seed)).tolist()
        assert sample(shifted, [u]) == sample(reference, [u])


@pytest.mark.parametrize('dtype', [torch.float64, torch.float32])
@pytest.mark.parametrize('name', ['hidden', 'revealed', 'empty', 'supplied', 'negative', 'negative fixed ends',
                                  'supplied and negative', 'slot pairs'])
def test_random_draws_and_laws_equal_scalar_implementation(dtype, name, device):
    for seed in range(3):
        toy, call = batch_call(103 + seed, dtype)
        call = on_device(call, device)
        own = conditions(toy)[name]
        short = own.copy()
        short.fields = short.fields[:1]
        if short.slot_absent:
            short.slot_absent = short.slot_absent[:1]
        if short.slot_endpoint_pairs:
            short.slot_endpoint_pairs = short.slot_endpoint_pairs[:1]
        evidence = [own, short, ChainEvidence.hidden(0)]
        pass_ = condition_pass(call, evidence)
        generator = torch.Generator().manual_seed(seed)
        for _ in range(4):
            uniforms = torch.rand(3, per_document(2), generator=generator, dtype=torch.float64).tolist()
            actual, expected = sample(pass_, uniforms), draw_oracle.sample(pass_, uniforms)
            assert [vars(x) for x in actual] == [vars(x) for x in expected]
        actual, expected = posterior(pass_), query_oracle.posterior(pass_)
        for a, b in zip([actual.log_relation, *actual.log_aliases], [expected.log_relation, *expected.log_aliases]):
            torch.testing.assert_close(a, b, atol=2e-6 if dtype == torch.float32 else 1e-12, rtol=0)
        for f, bank in enumerate(pass_.conditioned.banks):
            masks = call.field_masks(evidence, f)
            old_masks = draw_oracle.field_masks(call, evidence, f)
            assert all(torch.equal(a, b) for a, b in zip(masks, old_masks))
            event, unit = call.leaf_event(bank, evidence, f, call.padded())
            old_event, old_unit = draw_oracle.leaf_event(call, bank, evidence, f, call.padded())
            assert torch.equal(event, old_event) and torch.equal(unit, old_unit)
            leaf = pass_.inputs.leaves[f]
            torch.testing.assert_close(call._with_point_leaves(leaf, bank, evidence, f),
                                       draw_oracle._with_point_leaves(call, leaf, bank, evidence, f), rtol=0, atol=0)


def test_plain_point_union_counts_each_exact_alias_once():
    toy = Toy.random(91, soft=True)
    a, b = Point(0, 0), Point(1, 1)
    toy.canonical_alias[b.token, b.byte] = toy.canonical_alias[a.token, a.byte]
    call = toy.call()
    call.byte_query.requires_grad_()
    hidden = ChainEvidence.hidden(2)

    def event(points):
        result = hidden.copy()
        result.fields[0][1:3] = [Points(points), Points((b,))]
        return result
    expected, actual = [event(points) for points in ((a, b), (a, a, b))]
    nll, repeated_nll = [call.event_nll([own], [hidden]) for own in (expected, actual)]
    torch.testing.assert_close(repeated_nll, nll, atol=1e-12, rtol=0)
    for own in (expected, actual):
        torch.testing.assert_close(call.log_evidence([own]), nll.new_tensor([toy.log_mass(expected, expected)]),
                                   atol=1e-12, rtol=0)
    grads = [torch.autograd.grad(score.sum(), call.byte_query)[0] for score in (nll, repeated_nll)]
    torch.testing.assert_close(grads[1], grads[0], atol=1e-12, rtol=0)
    reference, repeated = [condition_pass(call, [own]) for own in (expected, actual)]
    baseline, law = [posterior(p).log_aliases[0] for p in (reference, repeated)]
    torch.testing.assert_close(law, baseline, atol=1e-12, rtol=0)
    assert torch.isfinite(law[0, 0, a.token, a.byte]) and torch.isfinite(law[0, 0, b.token, b.byte])
    u = torch.rand(per_document(2), generator=torch.Generator().manual_seed(7)).tolist()
    assert sample(repeated, [u]) == sample(reference, [u])


def test_each_draw_spec_equals_scalar_for_same_uniforms(device):
    toy, call = batch_call(27, torch.float64)
    call = on_device(call, device)
    pass_ = condition_pass(call, [ChainEvidence.hidden(n) for n in call.counts])
    specs = [('point', Point(1, 1)), ('token', 2), ('tokens', ()), ('tokens', (0,)),
             ('aliases', (Point(1, 0),), False),
             ('aliases', (Point(0, 0), Point(1, 0), Point(1, 1)), False),
             ('aliases', (Point(0, 0), Point(1, 0)), True), ('aliases', (), True)]
    generator = torch.Generator().manual_seed(7)
    uniforms = torch.rand(80, 2, generator=generator, dtype=torch.float64).tolist()
    entries = [(i % 2, (i // 2) % call.counts[i % 2], i % call.states, specs[i % len(specs)], tuple(u))
               for i, u in enumerate(uniforms)]
    bank = pass_.conditioned.banks[1]
    event, _ = call.leaf_event(bank, pass_.evidence, 1, call.padded())
    actual = _draw_values(call, pass_.conditioned.banks, [None, event, None, None, None], [[], entries, [], [], []])[1]
    expected = [draw_oracle._draw_value(pass_, bank, event, 1, d, q, state, spec, u)
                for d, q, state, spec, u in entries]
    assert actual == expected


def test_batched_categorical_retains_last_positive_roundoff_and_tiny_weights(device):
    generator = torch.Generator().manual_seed(19)
    weights = torch.randn(100, 17, generator=generator, dtype=torch.float64) * 900
    weights[:, -2:] = -torch.inf
    uniforms = torch.rand(100, generator=generator, dtype=torch.float64)
    uniforms[::7] = 1.
    actual = categorical(weights.to(device), uniforms.to(device))
    assert actual.tolist() == [draw_oracle.categorical(row, u) for row, u in zip(weights.tolist(), uniforms.tolist())]


def test_categorical_strict_tie_and_last_supported_index_across_tiles(device):
    weights = torch.full((5, 1051), -torch.inf, dtype=torch.float64, device=device)
    weights[:4, 1023] = 0.
    weights[:4, 1049] = 0.
    uniforms = torch.tensor([0., .5, 1., .49999999999999994, 0.], dtype=torch.float64, device=device)
    assert categorical(weights, uniforms).tolist() == [1023, 1049, 1049, 1023, -1]


def test_wide_pair_program_with_plain_and_padded_rows_preserves_draw_order(device):
    states, groups = (1024, 32) if device == "cuda" else (12, 3)
    toy, call = batch_call(7, torch.float32, tokens=10, bytes_=3, states=states, groups=groups)
    call = replace(on_device(call, device), gates=call.gates[:, :, :1].to(device))
    evidence = ChainEvidence.hidden(toy.slots)
    points = toy.points()[:8]
    pairs = tuple((start, end) for i, start in enumerate(points) for end in points[i:])
    evidence.set_slot_endpoint_pairs(0, 0, pairs)
    evidence.set_slot_endpoint_pairs(1, 1, pairs)
    evidence.fields[1][0] = Values((1, 2))
    pass_ = condition_pass(call, [evidence, ChainEvidence.hidden(1), ChainEvidence.hidden(0)])
    uniforms = torch.rand(12, 3, per_document(toy.slots), dtype=torch.float64,
                          generator=torch.Generator().manual_seed(17)).tolist()
    source = ProposalSource(call.canonical_alias.cpu())
    for streams in uniforms:
        expected = draw_oracle.sample(pass_, streams)
        actual = sample(pass_, streams, source=source, width=call.slots)
        assert [vars(x) for x in actual.samples] == [vars(x) for x in expected]
        canonical = source.draws(expected, call.slots, call.no_relation)
        assert actual.host == canonical.tolist()
        assert torch.equal(actual.device.cpu(), canonical)


@pytest.mark.parametrize("shape", [
    dict(slots=0, states=2, groups=1, relations=2, tokens=1, bytes_=1),
    dict(slots=1, states=1, groups=1, relations=2, tokens=1, bytes_=1),
    dict(slots=3, states=6, groups=3, relations=4, tokens=4, bytes_=3),
    dict(slots=2, states=4, groups=1, relations=1, tokens=2, bytes_=1),
])
def test_zero_slots_single_byte_and_all_empty_draws_equal_scalar(shape, device):
    toy = Toy.random(73, no_relation=shape["relations"] - 1, **shape)
    call = on_device(toy.call(), device)
    pass_ = condition_pass(call, [ChainEvidence.hidden(toy.slots)])
    uniforms = torch.rand(12, per_document(toy.slots), generator=torch.Generator().manual_seed(7),
                          dtype=torch.float64).tolist()
    for row in uniforms:
        assert [vars(x) for x in sample(pass_, [row])] == [vars(x) for x in draw_oracle.sample(pass_, [row])]


@pytest.mark.reference
@pytest.mark.parametrize('name', ['call0', 'call12', 'call25'])
@pytest.mark.parametrize('dtype', [torch.float64, torch.float32])
def test_recorded_draw_indices_equal_scalar(name, dtype):
    from dre.testing.reference import case
    from test_recorded_calls import _call, _evidence

    tensors, settings = case('circuit', name)
    original = _call(tensors, settings)
    # Three documents suffice to exercise recorded real supports without a large CPU replay.
    count = min(3, original.documents)
    changes = {}
    for field in fields(original):
        value = getattr(original, field.name)
        if isinstance(value, torch.Tensor):
            value = value.to(dtype) if value.is_floating_point() else value
            if field.name in ('byte_query', 'canonical'):
                value = value[:, :count]
            elif field.name not in ('log_initial', 'log_transition') and value.ndim and value.shape[0] == original.documents:
                value = value[:count]
            changes[field.name] = value
        elif isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
            changes[field.name] = [v.to(dtype)[:count] if v.shape[0] > 1 else v.to(dtype) for v in value]
    call = replace(original, counts=original.counts[:count], **changes)
    evidence = _evidence(settings['condition'][:count])
    pass_ = condition_pass(call, evidence)
    uniforms = torch.rand(count, per_document(call.slots), generator=torch.Generator().manual_seed(231), dtype=torch.float64).tolist()
    assert [vars(x) for x in sample(pass_, uniforms)] == [vars(x) for x in draw_oracle.sample(pass_, uniforms)]
