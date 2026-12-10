"""H174: scale-separated reads, exact warm starts, and learning through new paths."""

from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from dre.head.denoiser import Denoiser
from dre.head.field_query import FIELD_QUERY_KINDS, FieldQuery, field_query_width
from dre.head.state import FieldState, SlotLayout, SourceSupport
from dre.layout import BatchLayout
from dre.testing.gradients import assert_gradients


def earlier_tensors(hidden):
    inputs, middle = 5 * hidden + 20, 2 * hidden
    result = {}
    for name, first, last in (("in", inputs, middle), ("mid", middle, middle), ("out", middle, hidden)):
        result[f"field_query_{name}.weight"] = torch.randn(first, last, dtype=torch.double) / first**.5
        result[f"field_query_{name}.bias"] = torch.randn(last, dtype=torch.double) / first**.5
    return result


def earlier_read(tensors, values):
    for name in ("in", "mid", "out"):
        values = F.linear(values, tensors[f"field_query_{name}.weight"].t().contiguous(),
                          tensors[f"field_query_{name}.bias"])
        if name != "out":
            values = F.gelu(values)
    return values


def test_each_field_keeps_its_own_scale_and_plain_numbers():
    torch.manual_seed(174)
    query = FieldQuery(4, kind_width=3).double()
    fields = tuple(torch.randn(1, 2, 4, dtype=torch.double) * scale for scale in (0., .1, 1., 10., 100.))
    plain = tuple(torch.randn(1, 2, 5, dtype=torch.double) for _ in range(4))
    features = query.features(fields, plain)
    expected_sizes = torch.cat(tuple((field.square().mean(-1, keepdim=True) + query.query_norm.eps).sqrt()
                                     for field in fields), -1)
    expected = torch.cat(tuple(field / size for field, size in zip(fields, expected_sizes.split(1, -1))), -1)
    torch.testing.assert_close(features[..., :20], expected, atol=1e-14, rtol=1e-14)
    assert torch.equal(features[..., 20:40], torch.cat(plain, -1))
    torch.testing.assert_close(features[..., 40:45], expected_sizes.log())
    assert features.shape[-1] == query.first.in_features == query.first.out_features == field_query_width(4, 3)
    assert query.second.in_features == query.second.out_features == features.shape[-1]
    changed = (fields[0], fields[1] * 100, *fields[2:])
    changed_features = query.features(changed, plain)
    assert torch.equal(features[..., 8:20], changed_features[..., 8:20])
    assert torch.isfinite(query.read_fields(fields, plain)).all()


def test_warm_start_embeds_the_earlier_query_exactly():
    torch.manual_seed(175)
    query = FieldQuery(4, kind_width=3).double()
    tensors = earlier_tensors(4)
    query._embed_rust_query(tensors)
    fields = tuple(torch.randn(1, 3, 4, dtype=torch.double) for _ in range(5))
    plain = tuple(torch.randn(1, 3, 5, dtype=torch.double) for _ in range(4))
    actual = query.read_fields(fields, plain)
    expected = earlier_read(tensors, torch.cat((*fields, *plain), -1))
    assert torch.equal(actual, expected)
    assert not query.normalisation.count_nonzero()
    assert all(not parameter.count_nonzero() for layer in query.widen_second for parameter in layer.parameters())
    assert query.embedded_parameter_growth() == (
        sum(parameter.numel() for layer in (query.first, query.second, query.output) for parameter in layer.parameters())
        - sum(value.numel() for value in tensors.values()))
    assert not any(name.startswith("field_query_") for name, _ in query.named_parameters())


def test_warm_start_new_paths_receive_gradients_after_one_update():
    torch.manual_seed(176)
    query = FieldQuery(4, kind_width=3).double()
    query._embed_rust_query(earlier_tensors(4))
    fields = tuple(torch.randn(1, 3, 4, dtype=torch.double) for _ in range(5))
    plain = tuple(torch.randn(1, 3, 5, dtype=torch.double) for _ in range(4))
    target = torch.randn(1, 3, 4, dtype=torch.double)
    optimizer = torch.optim.SGD(query.parameters(), lr=.01)
    (query.read_fields(fields, plain) - target).square().sum().backward()
    assert query.normalisation.grad.abs().sum() > 0
    assert query.output.weight.grad[:, query.earlier_hidden:].abs().sum() > 0
    assert query.second.weight.grad[:query.earlier_hidden, query.earlier_hidden:].abs().sum() > 0
    for layer in query.widen_second:
        assert layer.weight.grad.abs().sum() > 0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    (query.read_fields(fields, plain) - target).square().sum().backward()
    for name, parameter in query.named_parameters():
        if name in query.new_parameter_names() or name.startswith(("first.", "second.", "output.")):
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert parameter.grad.abs().sum() > 0, name
    assert query.first.weight.grad[query.earlier_hidden:].abs().sum() > 0
    assert query.second.weight.grad[query.earlier_hidden:].abs().sum() > 0


def test_field_query_gradients_include_zero_vectors_and_normalisation():
    torch.manual_seed(177)
    query = FieldQuery(2, kind_width=2).double()
    vectors = torch.randn(1, 1, 5, 2, dtype=torch.double)
    vectors[..., 0, :] = 0
    numbers = torch.randn(1, 1, 4, 5, dtype=torch.double)
    assert_gradients(lambda v, p: query.read_fields(v.unbind(-2), p.unbind(-2)), vectors, numbers)


@pytest.mark.parametrize("beta", [0., 1., 4.])
def test_zero_field_vectors_have_finite_outputs_and_gradients(beta):
    torch.manual_seed(179)
    query = FieldQuery(4, kind_width=3).double()
    with torch.no_grad():
        query.normalisation.fill_(beta)
    vectors = torch.zeros(1, 1, 5, 4, dtype=torch.double, requires_grad=True)
    plain = tuple(torch.randn(1, 1, 5, dtype=torch.double) for _ in range(4))
    result = query.read_fields(vectors.unbind(-2), plain)
    result.sum().backward()
    assert torch.isfinite(result).all()
    assert torch.isfinite(vectors.grad).all()
    assert torch.isfinite(query.normalisation.grad).all()
    assert all(torch.isfinite(parameter.grad).all() for parameter in query.parameters() if parameter.grad is not None)


def test_complete_denoiser_call_is_float64_exact_at_conversion():
    torch.manual_seed(178)
    model = Denoiser(4, 2, 2, 4).double().eval()
    tensors = earlier_tensors(4)
    model.field_query._embed_rust_query(tensors)
    layout = BatchLayout.one_document_per_row([2], 3)
    slots = SlotLayout.from_rows([[(0, 0), (0, 1)]], layout, slots_per_row=3)
    support = SourceSupport.from_layout(layout, [[(0, 1), (1, 2)]], 2)
    state = FieldState(torch.tensor([[[1, 0, 1, -1, -1], [-1] * 5, [-1] * 5]]),
                       torch.zeros(1, 3, 5, dtype=torch.bool))
    banks = model.prepare(torch.randn(1, 3, 4, dtype=torch.double), torch.randn(1, 3, 4, dtype=torch.double), layout)
    args = (state, slots, banks, support, torch.randn(3, 4, dtype=torch.double),
            torch.randn(1, 4, 4, dtype=torch.double), torch.randn(2, 4, dtype=torch.double),
            torch.randn(4, 4, dtype=torch.double))
    actual = model(*args)
    with patch.object(model.field_query, "read_features",
                      lambda features: earlier_read(tensors, features[..., :model.field_query.earlier_inputs])):
        earlier = model(*args)
    for name in ("field_query", "slot_contrast", "query", "text_read_1", "graph_mixer_1",
                 "text_read_2", "graph_mixer_2", "slot_vectors"):
        assert torch.equal(getattr(actual, name), getattr(earlier, name)), name
    assert not actual.slot_vectors[:, 2].count_nonzero()


def test_warm_start_rejects_misshaped_trained_weights():
    query = FieldQuery(4, kind_width=3).double()
    tensors = earlier_tensors(4)
    tensors["field_query_in.weight"] = tensors["field_query_in.weight"][:-1]
    with pytest.raises(ValueError, match="snapshot shape"):
        query._embed_rust_query(tensors)
