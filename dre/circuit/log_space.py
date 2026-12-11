"""Log-space sums that keep every mass however far below the floating range it lies.

A value of −∞ is an exact zero mass. Shifts never carry gradient and never produce NaN, also not
in a backward pass through a row without mass.
"""

import os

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


def _free_memory() -> int:
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _product_tile_rows(a: torch.Tensor, count: int) -> int:
    # Two indexed operands, their sum, the shifted sum and its exponential can coexist.
    # Index vectors and each row's reductions also count toward the working memory.
    value_bytes = (5 * a.shape[-1] + 4) * a.element_size()
    index_bytes = 4 * (torch.iinfo(torch.long).bits // 8)
    return max(1, min(count, _free_memory() // (value_bytes + index_bytes)))


class _ExactProducts(torch.autograd.Function):
    """Range repairs without saving the gathered [unsafe outputs, values] table for backward."""

    @staticmethod
    def forward(ctx, a, b, batch, row, column):
        ctx.save_for_backward(a, b, batch, row, column)
        result = a.new_empty(batch.numel())
        first = 0
        while first < batch.numel():
            end = first + _product_tile_rows(a, batch.numel() - first)
            d, q, s = batch[first:end], row[first:end], column[first:end]
            table = d if b.shape[0] > 1 else torch.zeros_like(d)
            result[first:end] = log_sum(a[d, q, :] + b[table, :, s], -1)
            first = end
        return result

    @staticmethod
    def backward(ctx, gradient):
        a, b, batch, row, column = ctx.saved_tensors
        left = torch.zeros_like(a) if ctx.needs_input_grad[0] else None
        right = torch.zeros_like(b) if ctx.needs_input_grad[1] else None
        values = torch.arange(a.shape[-1], device=a.device)
        first = 0
        while first < batch.numel():
            end = first + _product_tile_rows(a, batch.numel() - first)
            d, q, s = batch[first:end], row[first:end], column[first:end]
            table = d if b.shape[0] > 1 else torch.zeros_like(d)
            scores = a[d, q, :] + b[table, :, s]
            weights = torch.exp(scores - finite(scores.amax(-1, keepdim=True)))
            total = weights.sum(-1, keepdim=True)
            weights *= torch.where(total > 0, gradient[first:end, None] / total.clamp_min(torch.finfo(a.dtype).tiny), 0)
            if left is not None:
                left.index_put_((d, q), weights, accumulate=True)
            if right is not None:
                right.index_put_((table[:, None], values[None, :], s[:, None]), weights, accumulate=True)
            del scores, weights, total
            first = end
        return left, right, None, None, None


def _shifted_mass(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if values.is_cuda:
        from dre.circuit._cuda_product import ShiftedMass

        return ShiftedMass.apply(values)
    top = values.detach().amax(-1, keepdim=True)
    return top, torch.exp(values - finite(top))


def _right_mass(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    top, mass = _shifted_mass(values.transpose(-1, -2))
    return top.transpose(-1, -2), mass.transpose(-1, -2)


class ProductTable:
    """A fixed right operand's shifted masses, reused across log-space products."""

    def __init__(self, values: torch.Tensor):
        self.values = values
        self.top, self.mass = _right_mass(values)


def log_product(a: torch.Tensor, b: torch.Tensor | ProductTable) -> torch.Tensor:
    """log Σ_v exp(a[..., q, v] + b[..., v, s]) over the whole floating range (`chain_log_product.rs:442`).

    One shifted matrix product; outputs at or below the range limit (where an underflowed term
    could matter) are recomputed by exact log-sums. CUDA fuses the shifts and the range repair
    around the matrix product. Backward recomputes repair weights instead of saving them.
    `a` is `[B, Q, V]`, `b` is `[B, V, S]` or `[1, V, S]`, optionally a fixed ProductTable.
    """
    a_top, a_mass = _shifted_mass(a)
    if isinstance(b, ProductTable):
        b_top, b_mass = b.top, b.mass
        b = b.values
    else:
        b_top, b_mass = _right_mass(b)
    mass = a_mass @ b_mass
    limit = product_limit(a.shape[-1], a.dtype)
    if mass.is_cuda:
        from dre.circuit._cuda_product import FinishProduct

        return FinishProduct.apply(a, b, a_top, b_top, mass, limit)

    absent = a_top.isneginf() | b_top.isneginf()
    unsafe = mass.detach() <= limit
    out = torch.log(torch.where(unsafe, 1., mass)) + finite(a_top) + finite(b_top)
    out = out.masked_fill(absent, NEG_INF)
    repair = unsafe & ~absent
    if bool(repair.any()):
        batch, row, column = repair.nonzero(as_tuple=True)
        exact = _ExactProducts.apply(a, b, batch, row, column)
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
