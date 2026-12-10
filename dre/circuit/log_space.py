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


def _free_memory(device: torch.device) -> int:
    """Free device bytes within this process's share; fragmented cached blocks are not assumed usable."""
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        allocated = torch.cuda.memory_allocated(device)
        limit = int(total * torch.cuda.get_per_process_memory_fraction(device))
        return max(0, min(free, limit - allocated))
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _product_tile_rows(a: torch.Tensor, count: int) -> int:
    # Two indexed operands, their sum, the shifted sum and its exponential can coexist.
    # Index vectors and each row's reductions also count toward the working memory.
    value_bytes = (5 * a.shape[-1] + 4) * a.element_size()
    index_bytes = 4 * (torch.iinfo(torch.long).bits // 8)
    return max(1, min(count, _free_memory(a.device) // (value_bytes + index_bytes)))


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


class ProductTable:
    """A fixed right operand's shifted masses, reused across log-space products."""

    def __init__(self, values: torch.Tensor):
        self.values = values
        top = values.detach().amax(-2, keepdim=True)
        self.shift = finite(top)
        self.absent = top.isneginf()
        self.mass = torch.exp(values - self.shift)
        # A finite left row has an exp(0)=1 pivot. A full binary rounding margin
        # above the existing repair limit also covers reduced-precision matmul.
        limit = 2 * product_limit(values.shape[-2], values.dtype)
        self.needs_repair = bool((self.mass.amin(-2) <= limit).any())


def log_product(a: torch.Tensor, b: torch.Tensor | ProductTable) -> torch.Tensor:
    """log Σ_v exp(a[..., q, v] + b[..., v, s]) over the whole floating range (`chain_log_product.rs:442`).

    One shifted matrix product; outputs at or below the range limit (where an underflowed term
    could matter) are recomputed by exact log-sums in tiles sized from the current free memory.
    Backward recomputes those tiles rather than retaining their quadratic gathered tables.
    `a` is `[B, Q, V]`, `b` is `[B, V, S]` or `[1, V, S]`, optionally a fixed ProductTable.
    """
    left_top = a.detach().amax(-1, keepdim=True)
    if isinstance(b, ProductTable):
        right, right_mass, right_absent = b.shift, b.mass, b.absent
        skip_repair = not b.needs_repair and not torch.is_grad_enabled()
        b = b.values
    else:
        right_top = b.detach().amax(-2, keepdim=True)
        right = finite(right_top)
        right_mass = torch.exp(b - right)
        right_absent = right_top.isneginf()
        skip_repair = False
    left = finite(left_top)
    mass = torch.exp(a - left) @ right_mass
    absent = left_top.isneginf() | right_absent
    if skip_repair:
        return (torch.log(mass) + left + right).masked_fill(absent, NEG_INF)
    unsafe = mass.detach() <= product_limit(a.shape[-1], a.dtype)
    out = torch.log(torch.where(unsafe, torch.ones_like(mass), mass)) + left + right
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
