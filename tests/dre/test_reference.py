import pytest
import torch

from dre.testing.gradients import assert_gradients
from dre.testing.reference import assert_matches


def recorded(expected, precise):
    return {"out": torch.tensor(expected, dtype=torch.float32), "out.f64": torch.tensor(precise, dtype=torch.float64)}


def test_a_value_within_the_rust_builds_own_rounding_is_accepted():
    values = recorded([1.0, 2.0], [1.0 + 1e-7, 2.0])
    assert_matches(torch.tensor([1.0 + 5e-8, 2.0], dtype=torch.float64), values, "out")


def test_a_value_further_off_than_the_rust_builds_own_rounding_is_refused():
    values = recorded([1.0, 2.0], [1.0 + 1e-7, 2.0])
    with pytest.raises(AssertionError, match="largest difference"):
        assert_matches(torch.tensor([1.0 + 1e-5, 2.0], dtype=torch.float64), values, "out")


def test_a_wrong_hand_written_gradient_is_refused():
    class WrongSquare(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x * x

        @staticmethod
        def backward(ctx, grad):
            (x,) = ctx.saved_tensors
            return grad * x

    assert_gradients(lambda x: x * x, torch.tensor([0.5, -1.5]))
    with pytest.raises(Exception):
        assert_gradients(WrongSquare.apply, torch.tensor([0.5, -1.5]))


def test_a_masked_log_potential_matches_the_same_infinity_and_not_a_finite_value():
    values = {"out": torch.tensor([float("-inf"), 0.5]), "out.allowed": torch.tensor(1e-6)}
    assert_matches(torch.tensor([float("-inf"), 0.5]), values, "out")
    with pytest.raises(AssertionError, match="largest difference"):
        assert_matches(torch.tensor([-1e30, 0.5]), values, "out")
