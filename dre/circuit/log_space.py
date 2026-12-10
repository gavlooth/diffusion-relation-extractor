"""Log-space sums that keep every mass however far below the floating range it lies.

A value of −∞ is an exact zero mass. Shifts never carry gradient and never produce NaN, also not
in a backward pass through a row without mass.
"""

import torch

NEG_INF = float("-inf")


def finite(shift: torch.Tensor) -> torch.Tensor:
    """A finite stand-in for a shift that may be ±∞; the shift cancels exactly (`finite_shift`)."""
    return torch.where(torch.isfinite(shift), shift, torch.zeros_like(shift))


def safe_log(x: torch.Tensor) -> torch.Tensor:
    """log x with exact −∞ at zero and a finite adjoint everywhere (`chain_kernels.rs:21`)."""
    tiny = torch.finfo(x.dtype).tiny
    return torch.where(x > 0, torch.log(x.clamp_min(tiny)), torch.full_like(x, NEG_INF))


def log_sum(x: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
    """log Σ e^x along `dim`; −∞ for a slice without mass."""
    top = finite(x.detach().amax(dim, keepdim=True))
    total = safe_log(torch.exp(x - top).sum(dim, keepdim=True)) + top
    return total if keepdim else total.squeeze(dim)


def log_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """e^a + e^b elementwise, in log space."""
    return log_sum(torch.stack(torch.broadcast_tensors(a, b)), 0)


def product_limit(values: int, dtype: torch.dtype) -> float:
    """Masses at or below this may have lost terms to underflow (`chain_log_product.rs:24`)."""
    info = torch.finfo(dtype)
    return values * info.tiny / info.eps


def log_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """log Σ_v exp(a[..., q, v] + b[..., v, s]) over the whole floating range (`chain_log_product.rs:442`).

    One shifted matrix product; every output whose shifted mass is at or below the range limit
    (where an underflowed term could matter) is recomputed as its own exact log-sum-exp.
    `a` is `[B, Q, V]`, `b` is `[B, V, S]` or `[1, V, S]`.
    """
    left = finite(a.detach().amax(-1, keepdim=True))
    right = finite(b.detach().amax(-2, keepdim=True))
    mass = torch.exp(a - left) @ torch.exp(b - right)
    unsafe = mass.detach() <= product_limit(a.shape[-1], a.dtype)
    out = torch.log(torch.where(unsafe, torch.ones_like(mass), mass)) + left + right
    if bool(unsafe.any()):
        batch, row, column = unsafe.nonzero(as_tuple=True)
        table = batch if b.shape[0] > 1 else torch.zeros_like(batch)
        exact = log_sum(a[batch, row, :] + b[table, :, column], -1)
        out = out.index_put((batch, row, column), exact)
    return out


def scatter_log_sum(rows: torch.Tensor, index: torch.Tensor, outputs: int) -> torch.Tensor:
    """Row e of `rows` `[E, W]` summed into output `index[e]`, in log space: `[outputs, W]`."""
    width = rows.shape[1]
    expanded = index.reshape(-1, 1).expand(-1, width)
    top = torch.full((outputs, width), NEG_INF, dtype=rows.dtype, device=rows.device)
    top = top.scatter_reduce(0, expanded, rows.detach(), "amax", include_self=True)
    top = finite(top)
    mass = torch.zeros((outputs, width), dtype=rows.dtype, device=rows.device)
    mass = mass.index_add(0, index, torch.exp(rows - top[index]))
    return safe_log(mass) + top
