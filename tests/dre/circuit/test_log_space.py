"""Range repairs tile their forward and adjoint without changing the log-space product."""

import pytest
import torch

from dre.circuit import log_space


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

    def memory(device):
        free.append(device)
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
    monkeypatch.setattr(log_space, "_free_memory", lambda device: 128 * 1024)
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


def test_cuda_tile_memory_respects_the_process_share(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (200, 1000))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 650)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 750)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: .8)
    assert log_space._free_memory(torch.device("cuda")) == 150
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 350)
    assert log_space._free_memory(torch.device("cuda")) == 200


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_repaired_product_keeps_values_and_gradients(monkeypatch):
    previous = torch.cuda.get_per_process_memory_fraction()
    torch.cuda.set_per_process_memory_fraction(.05)
    try:
        a, b = [value.detach().cuda().requires_grad_() for value in operands(2, 64, 128, 32, torch.float32, True)]
        expected = untiled_product(a, b)
        expected_gradients = torch.autograd.grad(expected, (a, b), torch.ones_like(expected))
        monkeypatch.setattr(log_space, "_free_memory", lambda device: 128 * 1024)
        actual = log_space.log_product(a, b)
        actual_gradients = torch.autograd.grad(actual, (a, b), torch.ones_like(actual))
        with torch.no_grad():
            for values in (b, b.clamp_min(-11)):
                expected_cached = log_space.log_product(a, values)
                cached = log_space.log_product(a, log_space.ProductTable(values))
                torch.testing.assert_close(cached, expected_cached, atol=0, rtol=0)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-6)
        for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
            torch.testing.assert_close(actual_gradient, expected_gradient, atol=2e-5, rtol=2e-5)
    finally:
        torch.cuda.set_per_process_memory_fraction(previous)
