"""Log products and gated messages preserve mass and the first-order adjoint."""

import pytest
import torch

from dre.circuit import log_space
from dre.circuit.transfer import Transfer


def untiled_product(a, b):
    left = log_space.finite(a.detach().amax(-1, keepdim=True))
    right = log_space.finite(b.detach().amax(-2, keepdim=True))
    mass = torch.exp(a - left) @ torch.exp(b - right)
    unsafe = mass.detach() <= log_space.product_limit(a.shape[-1], a.dtype)
    result = torch.log(torch.where(unsafe, torch.ones_like(mass), mass)) + left + right
    if bool(unsafe.any()):
        batch, row, column = unsafe.nonzero(as_tuple=True)
        table = batch if b.shape[0] > 1 else torch.zeros_like(batch)
        exact = log_space.log_sum(a[batch, row, :] + b[table, :, column], -1)
        result = result.index_put((batch, row, column), exact)
    return result


def operands(batch, rows, values, columns, dtype, shared):
    generator = torch.Generator().manual_seed(19)
    a = torch.randn(batch, rows, values, dtype=dtype, generator=generator) - 1000
    b = torch.randn(1 if shared else batch, values, columns, dtype=dtype, generator=generator) - 1000
    a[..., 0] = 0
    b[:, 1, :] = 0
    a[:, -1, :] = -torch.inf  # exactly absent outputs must also have finite zero adjoints
    b[:, :, -1] = -torch.inf
    return a.requires_grad_(), b.requires_grad_()


@pytest.mark.parametrize("shared", [False, True])
def test_float64_tiles_equal_the_untiled_product_exactly(monkeypatch, shared):
    a, b = operands(2, 5, 7, 4, torch.float64, shared)
    expected = untiled_product(a, b)
    weights = torch.arange(expected.numel(), dtype=a.dtype).reshape_as(expected) + 1
    expected_gradients = torch.autograd.grad(expected, (a, b), weights)
    free = []

    def memory():
        free.append(True)
        return 2 * ((5 * a.shape[-1] + 4) * a.element_size() + 4 * 8)

    monkeypatch.setattr(log_space, "_free_memory", memory)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda tensor: (saved.append(tensor.shape), tensor)[1], lambda tensor: tensor):
        actual = log_space.log_product(a, b)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual_gradients = torch.autograd.grad(actual, (a, b), weights)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual_gradient, expected_gradient, atol=1e-13, rtol=1e-13)
    assert len(free) > 2  # both passes consult the current memory for multiple tiles
    assert torch.Size([expected.numel(), a.shape[-1]]) not in saved


def test_float32_document_slot_shapes_keep_values_and_gradients(monkeypatch):
    a, b = operands(2, 64, 128, 32, torch.float32, True)
    expected = untiled_product(a, b)
    expected_gradients = torch.autograd.grad(expected, (a, b), torch.ones_like(expected))
    monkeypatch.setattr(log_space, "_free_memory", lambda: 128 * 1024)
    actual = log_space.log_product(a, b)
    actual_gradients = torch.autograd.grad(actual, (a, b), torch.ones_like(actual))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-6)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual_gradient, expected_gradient, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shared", [False, True])
def test_fixed_product_table_preserves_underflow_repairs_and_absent_columns(dtype, shared):
    a, b = operands(2, 5, 7, 4, dtype, shared)
    with torch.no_grad():
        for values in (b, b.clamp_min(-11)):
            table = log_space.ProductTable(values)
            for offset in (0., -13., 7.):
                expected = log_space.log_product(a + offset, values)
                actual = log_space.log_product(a + offset, table)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_product_matches_dense_log_sum_on_full_state_axis(dtype):
    a, b = [v.detach().cuda() for v in operands(2, 8, 1024, 17, dtype, True)]
    a[:, 1] = a[:, 0]
    a[:, 2] = -torch.inf
    a[:, 2, 2] = 0
    b[:, :, 2] = -torch.inf
    b[:, 3, 2] = 0  # supported operands, but no joint term in (row 2, column 2)
    b[:, :, 3] = b[:, :, 0]
    a[:, 4] = -torch.inf
    a[:, 4, 0] = 0
    b[:, 0, 4] = -94 if dtype == torch.float32 else -720  # positive but subnormal shifted product
    b = b.transpose(1, 2).contiguous().transpose(1, 2)
    a, b = a.requires_grad_(), b.requires_grad_()
    # Compute the oracle on the rounded log scores for repairs, including the fp32 input add.
    expected = log_space.log_sum((a.unsqueeze(-1) + b.unsqueeze(1)).double(), 2)
    actual = log_space.log_product(a, b)
    grad = torch.linspace(-1., 1., actual.numel(), device='cuda', dtype=dtype).reshape_as(actual)
    tol = 2e-5 if dtype == torch.float32 else 2e-12
    torch.testing.assert_close(actual.double(), expected, atol=tol, rtol=2e-7 if dtype == torch.float32 else 0)
    for ours, oracle in zip(torch.autograd.grad(actual, (a, b), grad),
                            torch.autograd.grad(expected, (a, b), grad.double()), strict=True):
        torch.testing.assert_close(ours, oracle, atol=tol, rtol=tol)
    with torch.no_grad():
        torch.testing.assert_close(log_space.log_product(a, log_space.ProductTable(b)), actual, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gated_messages_match_the_dense_normalised_transition():
    rng = torch.Generator(device='cuda').manual_seed(151)
    states, groups, rows = 1024, 32, 4
    w = torch.randn(1, states, states, device='cuda', generator=rng)
    w[0, 3] = -torch.inf
    w[0, :, 10] = -torch.inf
    w[0, :, 11] = w[0, :, 8]
    gate = torch.randn(rows, 1, groups, groups, device='cuda', generator=rng)
    message = torch.randn(rows, states, device='cuda', generator=rng)
    message[1] = message[0]
    message[2, :32] = -torch.inf
    message[3] = -torch.inf
    inputs = tuple(t.requires_grad_() for t in (w, gate, message))
    transfer = Transfer(w, groups)
    norms = transfer.normalisers(gate)[:, 0]
    forward = transfer.forward_message(0, message, gate[:, 0], norms)
    backward = transfer.backward_message(0, message, gate[:, 0], norms)

    group = torch.arange(states, device='cuda') // (states // groups)
    dense = w[0].double() + gate[:, 0, group[:, None], group[None, :]].double()
    norm_oracle = log_space.log_sum(dense, -1)
    dense = dense - log_space.finite(norm_oracle).unsqueeze(-1)
    forward_oracle = log_space.log_sum(dense + message.double().unsqueeze(-1), 1)
    backward_oracle = log_space.log_sum(dense + message.double().unsqueeze(1), 2)
    actual = (norms, forward, backward)
    expected = (norm_oracle, forward_oracle, backward_oracle)
    for ours, oracle in zip(actual, expected, strict=True):
        torch.testing.assert_close(ours.double(), oracle, atol=4e-6, rtol=2e-6)
    grad = tuple(torch.randn(t.shape, device='cuda', generator=rng) for t in actual)
    # An impossible transition has no mass in either direction and no adjoint.
    grad = tuple(g.masked_fill(t.isneginf(), 0.) for g, t in zip(grad, expected, strict=True))
    for ours, oracle in zip(torch.autograd.grad(actual, inputs, grad),
                            torch.autograd.grad(expected, inputs, tuple(g.double() for g in grad)), strict=True):
        torch.testing.assert_close(ours, oracle, atol=8e-6, rtol=2e-5)
