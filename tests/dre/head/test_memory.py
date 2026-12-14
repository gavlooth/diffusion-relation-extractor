"""Trajectory memory gradients, history and document separation."""

import torch

from dre.head.memory import DocumentMemory, MEMORY_SCALARS
from dre.testing.gradients import assert_gradients


def test_memory_advance_has_correct_input_gradients():
    torch.manual_seed(8)
    memory = DocumentMemory(pooled_width=2, width=2).double()
    document, slots = (torch.randn(1, 2, dtype=torch.double) for _ in range(2))
    scalars = torch.randn(1, len(MEMORY_SCALARS), dtype=torch.double)
    state = torch.randn(1, 2, dtype=torch.double)
    assert_gradients(memory.advance, state, document, slots, scalars)


def test_current_read_retains_raw_scalars_and_full_pools():
    memory = DocumentMemory(pooled_width=3, width=512)
    document, slots = torch.randn(2, 3), torch.randn(2, 3)
    scalars = torch.randn(2, len(MEMORY_SCALARS))
    current = memory.inputs(document, slots, scalars)
    assert [layer.out_features for layer in memory.scalar_lifts] == [128, 128, 128, 64, 64, 64, 128]
    torch.testing.assert_close(current[:, :3], torch.nn.functional.rms_norm(document, (3,), eps=1e-5))
    torch.testing.assert_close(current[:, 3:6], torch.nn.functional.rms_norm(slots, (3,), eps=1e-5))
    torch.testing.assert_close(current[:, 6:6 + len(MEMORY_SCALARS)], scalars)


def test_memory_replay_reaches_initial_state_and_earlier_reads():
    torch.manual_seed(9)
    memory = DocumentMemory(pooled_width=3, width=4).double()
    document = torch.randn(2, 3, dtype=torch.double, requires_grad=True)
    scalars = torch.randn(2, len(MEMORY_SCALARS), dtype=torch.double, requires_grad=True)
    first = memory.advance(memory.initial(2, "cpu"), document, document, scalars)
    second = memory.advance(first, torch.ones_like(document), document * 0, scalars * 0)
    second.square().sum().backward()
    assert document.grad.abs().sum() > 0 and scalars.grad.abs().sum() > 0
    assert memory.initial_state.grad.abs().sum() > 0
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in memory.parameters())


def test_other_documents_and_counterfactual_reads_do_not_change_memory():
    torch.manual_seed(10)
    memory = DocumentMemory(pooled_width=3, width=4)
    document, slots = torch.randn(2, 3), torch.randn(2, 3)
    scalars = torch.randn(2, len(MEMORY_SCALARS))
    incoming = memory.initial(2, "cpu")
    before = incoming.detach().clone()
    result = memory.advance(incoming, document, slots, scalars)
    document[1] += 100
    slots[1] -= 100
    scalars[1] += 100
    after = memory.advance(incoming, document, slots, scalars)
    torch.testing.assert_close(result[0], after[0])
    torch.testing.assert_close(incoming, before)
    assert not torch.equal(result[1], after[1])


def test_memory_inputs_zero_pool_gradient_matches_rms_norm_eps():
    import math

    memory = DocumentMemory(pooled_width=3, width=4)
    document = torch.zeros(2, 3, requires_grad=True)
    slots = torch.zeros(2, 3, requires_grad=True)
    scalars = torch.zeros(2, len(MEMORY_SCALARS))
    current = memory.inputs(document, slots, scalars)
    current[:, :6].sum().backward()
    expected = torch.full((2, 3), 1.0 / math.sqrt(1e-5))
    torch.testing.assert_close(document.grad, expected)
    torch.testing.assert_close(slots.grad, expected)
