"""Gradient checks of a part against numerical differences."""

import torch
from torch.autograd import gradcheck


def assert_gradients(function, *inputs: torch.Tensor) -> None:
    """The automatic gradient of `function` equals numerical differences, in 64-bit.

    `inputs` are small tensors; each is checked. `function` must use only its arguments and
    64-bit parameters, so a part is converted with `.double()` before it is passed here.
    """
    prepared = tuple(value.detach().double().requires_grad_(True) for value in inputs)
    if not gradcheck(function, prepared, check_undefined_grad=False):
        raise AssertionError("automatic gradient differs from numerical differences")
