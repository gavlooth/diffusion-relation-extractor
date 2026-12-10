import pytest
import torch
from torch.func import functional_call

from dre.encoder.grassmann import GrassmannMixer, _pair_mean, _plucker
from dre.layout import BatchLayout

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module", autouse=True)
def cuda_precision():
    if not torch.cuda.is_available():
        pytest.skip("Grassmann compilation checks require CUDA")
    torch.cuda.set_per_process_memory_fraction(0.3)
    matmul, cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = matmul, cudnn


def small(seed=0):
    torch.manual_seed(seed)
    module = GrassmannMixer(4, rank=3, offsets=(1, 2), dropout=0).double().cuda().eval()
    with torch.no_grad():
        module.output_gate.fill_(1)
        module.project.bias.fill_(0.2)
    return module


def inputs(layout, seed=1):
    torch.manual_seed(seed)
    return torch.randn(layout.batch, layout.tokens, 4, dtype=torch.float64, device="cuda", requires_grad=True)


def explicit_layer(module, u, layout):
    """Independent per-document formula: project each normalized wedge before averaging."""
    rows = []
    for row, lengths in enumerate(layout.documents_per_row):
        documents, first = [], 0
        for length in lengths:
            x = u[row, first:first + length]
            z = module.reduce(x)
            outputs = []
            for token in range(length):
                partners = []
                for offset in module.offsets:
                    for other in (token - offset, token + offset):
                        if 0 <= other < length:
                            p = torch.stack([z[token, i] * z[other, j] - z[token, j] * z[other, i]
                                             for i in range(module.rank) for j in range(i + 1, module.rank)])
                            partners.append(module.project(p / p.norm().clamp_min(module.plucker_epsilon)))
                g = torch.stack(partners).mean(0) if partners else torch.zeros_like(x[token])
                alpha = torch.sigmoid(module.gate(torch.cat((x[token], g))))
                y = module.dropout(module.norm(alpha * x[token] + (1 - alpha) * g))
                outputs.append(module.output_gate * (y - x[token]))
            documents.append(torch.stack(outputs))
            first += length
        documents.append(u.new_zeros(layout.tokens - first, module.width))
        rows.append(torch.cat(documents))
    return torch.stack(rows)


def fresh_graph_gradcheck(function, values, *, eps=1e-6):
    """Gradcheck retains only this adapter; each real compiled VJP gets a fresh graph.

    PyTorch's default buffer donation requires retain_graph=False on the compiled
    backward. No derivative is supplied by the adapter: it calls real autograd.
    """
    class FreshGraph(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *points):
            ctx.save_for_backward(*points)
            with torch.enable_grad():
                fresh = tuple(point.detach().requires_grad_(True) for point in points)
                result = function(*fresh)
            return result.detach()

        @staticmethod
        def backward(ctx, gradient):
            with torch.enable_grad():
                fresh = tuple(point.detach().requires_grad_(True) for point in ctx.saved_tensors)
                result = function(*fresh)
                return torch.autograd.grad(result, fresh, gradient, create_graph=False, retain_graph=False)

    assert torch.autograd.gradcheck(FreshGraph.apply, values, eps=eps, check_undefined_grad=False)


def test_plucker_equals_the_dense_wedge_and_both_antisymmetries():
    torch.manual_seed(2)
    a, b = torch.randn(2, 3, 5, dtype=torch.float64, device="cuda")
    i, j = torch.triu_indices(5, 5, 1, device="cuda")
    dense = a.unsqueeze(-1) * b.unsqueeze(-2) - b.unsqueeze(-1) * a.unsqueeze(-2)
    p = _plucker(a, b, i, j)
    assert torch.equal(p, dense[..., i, j])
    assert torch.equal(_plucker(a, b, j, i), -p)
    assert torch.equal(_plucker(b, a, i, j), -p)


def test_layer_equals_independent_pairwise_projection_and_real_partner_mean():
    module = small()
    layout = BatchLayout.packed([[3, 1], [2, 2]], 6, device="cuda")
    u = inputs(layout)
    actual = module(u, layout)
    expected = explicit_layer(module, u, layout)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
    incoming = torch.randn_like(actual)
    actual_vjp = torch.autograd.grad(actual, (u, *module.parameters()), incoming)
    expected_vjp = torch.autograd.grad(expected, (u, *module.parameters()), incoming)
    for actual_gradient, reference_gradient in zip(actual_vjp, expected_vjp):
        torch.testing.assert_close(actual_gradient, reference_gradient, rtol=1e-11, atol=1e-11)


def test_packed_padding_input_and_every_parameter_pass_gradcheck():
    module = small(3)
    layout = BatchLayout.packed([[2, 2]], 5, device="cuda")
    parameters = dict(module.named_parameters())
    values = (inputs(layout, 4), *(parameter.detach().requires_grad_(True) for parameter in parameters.values()))
    fresh_graph_gradcheck(lambda u, *state: functional_call(module, dict(zip(parameters, state)), (u, layout)), values)


def test_packed_and_separate_documents_have_equal_outputs_and_input_vjps():
    module = small()
    packed = BatchLayout.packed([[3, 2], [4]], 7, device="cuda")
    separate = BatchLayout.packed([[3], [2], [4]], 7, device="cuda")
    u = inputs(packed)
    apart = torch.zeros(3, 7, 4, dtype=torch.float64, device="cuda")
    apart[0, :3], apart[1, :2], apart[2, :4] = u[0, :3].detach(), u[0, 3:5].detach(), u[1, :4].detach()
    apart.requires_grad_(True)
    together, alone = module(u, packed), module(apart, separate)
    slices = [(0, 0, 3, 0), (0, 3, 5, 1), (1, 0, 4, 2)]
    incoming, separate_incoming = torch.randn_like(together), torch.zeros_like(alone)
    for row, first, last, document in slices:
        torch.testing.assert_close(together[row, first:last], alone[document, :last - first], rtol=1e-11, atol=1e-11)
        separate_incoming[document, :last - first] = incoming[row, first:last]
    packed_vjp = torch.autograd.grad(together, u, incoming)[0]
    separate_vjp = torch.autograd.grad(alone, apart, separate_incoming)[0]
    for row, first, last, document in slices:
        torch.testing.assert_close(packed_vjp[row, first:last], separate_vjp[document, :last - first], rtol=1e-11, atol=1e-11)


def test_nan_padding_never_changes_real_outputs_or_gradients():
    module = small()
    layout = BatchLayout.packed([[2, 3], [3, 1]], 6, device="cuda")
    source = inputs(layout)
    clean = source.detach().masked_fill(layout.invalid, 0).requires_grad_(True)
    dirty = source.detach().masked_fill(layout.invalid, float("nan")).requires_grad_(True)
    expected, actual = module(clean, layout), module(dirty, layout)
    assert torch.equal(actual, expected)
    assert torch.count_nonzero(actual.masked_select(layout.invalid)) == 0
    incoming = torch.randn_like(actual)
    clean_vjp = torch.autograd.grad(expected, clean, incoming)[0]
    dirty_vjp = torch.autograd.grad(actual, dirty, incoming)[0]
    assert torch.equal(clean_vjp, dirty_vjp)
    assert torch.count_nonzero(dirty_vjp.masked_select(layout.invalid)) == 0
    assert torch.isfinite(dirty_vjp).all()


def test_other_documents_cannot_change_a_document_or_receive_its_gradient():
    module = small()
    layout = BatchLayout.packed([[3, 2], [4]], 6, device="cuda")
    u = inputs(layout)
    changed = u.detach().clone().requires_grad_(True)
    with torch.no_grad():
        changed[0, 3:] += 10
        changed[1] -= 10
    actual, perturbed = module(u, layout), module(changed, layout)
    assert torch.equal(actual[0, :3], perturbed[0, :3])
    gradient = torch.autograd.grad(actual[0, :3].sum(), u)[0]
    assert torch.count_nonzero(gradient[0, :3]) > 0
    assert torch.count_nonzero(gradient[0, 3:]) == 0
    assert torch.count_nonzero(gradient[1]) == 0


def test_singletons_have_no_projected_bias_or_cross_document_partners():
    module = small()
    layout = BatchLayout.packed([[1], [1, 1]], 6, device="cuda")
    u = inputs(layout)
    expected = module(u, layout)
    with torch.no_grad():
        module.project.bias.fill_(25)
    actual = module(u, layout)
    assert torch.equal(actual, expected)
    torch.testing.assert_close(actual, explicit_layer(module, u, layout), rtol=1e-11, atol=1e-11)
    bias_gradient = torch.autograd.grad(actual.sum(), module.project.bias)[0]
    assert torch.count_nonzero(bias_gradient) == 0


def test_zero_delta_preserves_zero_branch_gradients_and_learns_after_one_step():
    torch.manual_seed(5)
    module = GrassmannMixer(4, rank=3, offsets=(1, 2)).double().cuda().train()
    layout = BatchLayout.packed([[2, 3]], 6, device="cuda")
    u = (10 + torch.arange(24, dtype=torch.float64, device="cuda")).reshape(1, 6, 4).requires_grad_(True)
    optimizer = torch.optim.SGD(module.parameters(), lr=0.01)
    delta = module(u, layout)
    assert torch.count_nonzero(delta) == 0
    delta.sum().backward()
    assert torch.count_nonzero(u.grad) == 0
    assert torch.isfinite(module.output_gate.grad).all()
    assert torch.count_nonzero(module.output_gate.grad) > 0
    for name, parameter in module.named_parameters():
        if name != "output_gate":
            assert parameter.grad is not None
            assert torch.count_nonzero(parameter.grad) == 0
    optimizer.step()
    moved = module(u, layout)
    assert torch.isfinite(moved).all()
    assert torch.count_nonzero(moved) > 0
    assert torch.count_nonzero(moved.masked_select(layout.invalid)) == 0


@pytest.mark.parametrize("case", ["above", "zero", "below", "kink_radial", "kink_tangential"])
def test_compiled_pair_values_and_selected_vjps_include_every_clamp_branch(case):
    epsilon = 1e-8
    source = torch.tensor([[[1., 0., 0.], [2., 0., 0.], [3., 4., 5.]]], dtype=torch.float64, device="cuda")
    if case == "above":
        source[0, :2] = torch.tensor([[1., 2., 3.], [3., 1., 0.]], dtype=torch.float64, device="cuda")
    elif case == "below":
        scale = (epsilon / 2) ** 0.5
        source[0, :2] = torch.tensor([[scale, 0., 0.], [0., scale, 0.]], dtype=torch.float64, device="cuda")
    elif case.startswith("kink_"):
        source[0, 1] = torch.tensor([0., epsilon, 0.], dtype=torch.float64, device="cuda")
    z = source.requires_grad_(True)
    layout = BatchLayout.packed([[2]], 3, device="cuda")
    i, j = torch.triu_indices(3, 3, 1, device="cuda")
    p = torch.stack([z[0, 0, a] * z[0, 1, b] - z[0, 0, b] * z[0, 1, a] for a, b in zip(i.tolist(), j.tolist())])
    norm = p.norm().item()
    if case == "above":
        assert norm > epsilon
    elif case == "zero":
        assert norm == 0
    elif case == "below":
        assert 0 < norm < epsilon
    else:
        assert norm == epsilon
    normalized = p / p.norm().clamp_min(epsilon)
    reference = torch.stack((normalized, -normalized, torch.zeros_like(normalized))).unsqueeze(0)
    actual, counts = _pair_mean(z, layout.doc_end, (1, 2), i, j, epsilon)
    assert torch.equal(counts, torch.tensor([[1, 1, 0]], dtype=torch.int32, device="cuda"))
    incoming = torch.zeros_like(actual)
    incoming[0, 0, 1 if case == "kink_tangential" else 0] = 1
    expected_vjp = torch.autograd.grad(reference, z, incoming)[0]
    actual_vjp = torch.autograd.grad(actual, z, incoming)[0]
    torch.testing.assert_close(actual, reference, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(actual_vjp, expected_vjp, rtol=1e-11, atol=1e-11)
    if not case.startswith("kink_"):
        step = 1e-6 if case == "above" else epsilon / (4 * source[0, :2].norm(dim=-1).max().item())
        fresh_graph_gradcheck(lambda x: _pair_mean(x, layout.doc_end, (1, 2), i, j, epsilon)[0], (z,), eps=step)


def test_rank32_float32_all_coordinates_rows_offsets_and_collinear_rounding():
    torch.manual_seed(6)
    layout = BatchLayout.packed([[18, 1], [2, 17]], 20, device="cuda")
    module = GrassmannMixer(4).cuda()
    z = torch.randn(2, 20, 32, device="cuda", requires_grad=True)
    i, j = module.pairs
    actual, counts = _pair_mean(z, layout.doc_end, module.offsets, i, j, module.plucker_epsilon)
    expected, expected_counts = [], []
    for row, lengths in enumerate(layout.documents_per_row):
        features, degrees, first = [], [], 0
        for length in lengths:
            for token in range(length):
                partners = [other for distance in module.offsets for other in (token - distance, token + distance) if 0 <= other < length]
                values = []
                for other in partners:
                    p = _plucker(z[row, first + token], z[row, first + other], i, j)
                    values.append(p / p.norm().clamp_min(module.plucker_epsilon))
                features.append(torch.stack(values).mean(0) if values else z.new_zeros(i.numel()))
                degrees.append(len(partners))
            first += length
        features.extend(z.new_zeros(i.numel()) for _ in range(20 - first))
        degrees.extend([0] * (20 - first))
        expected.append(torch.stack(features))
        expected_counts.append(degrees)
    reference = torch.stack(expected)
    assert torch.equal(counts, torch.tensor(expected_counts, dtype=torch.int32, device="cuda"))
    operations = i.numel() + 2 * module.rank + 2 * len(module.offsets)
    rounding = operations * torch.finfo(z.dtype).eps
    tolerance = rounding / (1 - rounding)
    torch.testing.assert_close(actual, reference, rtol=tolerance, atol=tolerance)
    incoming = torch.randn_like(actual)
    actual_vjp = torch.autograd.grad(actual, z, incoming)[0]
    reference_vjp = torch.autograd.grad(reference, z, incoming)[0]
    torch.testing.assert_close(actual_vjp, reference_vjp, rtol=tolerance, atol=tolerance)
    collinear = torch.zeros(1, 3, 32, device="cuda")
    collinear[0, :2, :2] = 1 + 2 ** -12
    collinear.requires_grad_(True)
    two = BatchLayout.packed([[2]], 3, device="cuda")
    result = _pair_mean(collinear, two.doc_end, module.offsets, i, j, module.plucker_epsilon)[0]
    assert torch.count_nonzero(result) == 0
    p = _plucker(collinear[0, 0], collinear[0, 1], i, j) / module.plucker_epsilon
    reference = torch.stack((p, -p, torch.zeros_like(p))).unsqueeze(0)
    incoming = torch.zeros_like(result)
    incoming[0, 0, 0], incoming[0, 1, 0] = 1., -2.
    actual_vjp = torch.autograd.grad(result, collinear, incoming)[0]
    reference_vjp = torch.autograd.grad(reference, collinear, incoming)[0]
    assert torch.equal(actual_vjp, reference_vjp)
