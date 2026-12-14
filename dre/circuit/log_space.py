"""Log-space sums that keep every mass however far below the floating range it lies.

A value of −∞ is an exact zero mass and has zero adjoint. NaN is invalid, not zero mass.
"""

import os

import torch

NEG_INF = float("-inf")


def finite(shift: torch.Tensor) -> torch.Tensor:
    """A finite stand-in for a shift that may be ±∞; the shift cancels exactly (`finite_shift`)."""
    return shift.masked_fill(shift.isinf(), 0.)


def split_shift(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep row contrasts separate from a common scale, without differentiating the shift."""
    shift = finite(x.detach().amax(-1, keepdim=True))
    return x - shift, shift.squeeze(-1)


def split_slot_shift(message, padded, *, emission=None, previous=None):
    """Center a slot message, add zero scale for padding and optionally carry its previous message."""
    if (message.is_cuda and message.numel() and not torch.is_grad_enabled()
            and message.dtype in (torch.float32, torch.float64)
            and (emission is None or emission.dtype == message.dtype)
            and (previous is None or previous.dtype == message.dtype)):
        from dre.circuit._cuda_product import shift_slot

        return shift_slot(message, padded, emission, previous)
    if emission is not None:
        message = message + emission
    centered, scale = split_shift(message)
    if previous is not None:
        centered = torch.where(padded.unsqueeze(-1), previous, centered)
    return centered, scale.masked_fill(padded, 0.)


def safe_log(x: torch.Tensor) -> torch.Tensor:
    """log x with exact −∞ and zero adjoint for nonpositive inputs."""
    return x.clamp_min(torch.finfo(x.dtype).tiny).log().masked_fill(x <= 0, NEG_INF)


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


def adjoint_ceiling(a: torch.Tensor, b: torch.Tensor, columns: int) -> float:
    """Keep the pre-exponentiation GEMM adjoints finite, including shared-table sums."""
    batches, rows, _ = a.shape
    return 0.5 * torch.finfo(a.dtype).max / max(2, columns, rows * (batches if b.shape[0] == 1 else 1))


class _FinishProduct(torch.autograd.Function):
    """Finish the CPU matmul, recomputing exact log weights for forward or adjoint repairs."""

    @staticmethod
    def forward(ctx, a, b, a_top, b_top, mass, limit):
        absent = a_top.isneginf() | b_top.isneginf()
        repair = (mass <= limit) & ~absent
        out = torch.log(mass) + finite(a_top) + finite(b_top)
        out.masked_fill_(absent & ~mass.isnan(), NEG_INF)
        batch, row, column = repair.nonzero(as_tuple=True)
        first = 0
        while first < batch.numel():
            end = first + _product_tile_rows(a, batch.numel() - first)
            d, q, s = batch[first:end], row[first:end], column[first:end]
            table = d if b.shape[0] > 1 else torch.zeros_like(d)
            out[d, q, s] = log_sum(a[d, q, :] + b[table, :, s], -1)
            first = end
        ctx.save_for_backward(a, b, absent, mass)
        ctx.limit = limit
        return out

    @staticmethod
    def backward(ctx, gradient):
        a, b, absent, mass = ctx.saved_tensors
        unsafe = (mass <= ctx.limit) | (gradient.abs() > mass * adjoint_ceiling(a, b, mass.shape[-1]))
        skip = absent | unsafe
        dm = (gradient / mass.masked_fill(skip, 1.)).masked_fill_(skip, 0.)
        batch, row, column = (unsafe & ~absent).nonzero(as_tuple=True)
        left = torch.zeros_like(a) if ctx.needs_input_grad[0] and batch.numel() else None
        right = torch.zeros_like(b) if ctx.needs_input_grad[1] and batch.numel() else None
        values = torch.arange(a.shape[-1], device=a.device) if right is not None else None
        first = 0
        while first < batch.numel():
            end = first + _product_tile_rows(a, batch.numel() - first)
            d, q, s = batch[first:end], row[first:end], column[first:end]
            table = d if b.shape[0] > 1 else torch.zeros_like(d)
            scores = a[d, q, :] + b[table, :, s]
            weights = torch.exp(scores - finite(scores.amax(-1, keepdim=True)))
            total = weights.sum(-1, keepdim=True)
            empty = total <= 0
            seed = gradient[d, q, s].unsqueeze(-1).masked_fill(empty, 0.)
            weights *= seed / total.masked_fill(empty, 1.)
            if left is not None:
                left.index_put_((d, q), weights, accumulate=True)
            if right is not None:
                right.index_put_((table[:, None], values[None, :], s[:, None]), weights, accumulate=True)
            del scores, weights, total
            first = end
        return left, right, None, None, dm, None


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
    around the matrix product. Backward also repairs outputs whose shifted adjoints could overflow.
    `a` is `[B, Q, V]`, `b` is `[B, V, S]` or `[1, V, S]`, optionally a fixed ProductTable.
    """
    a_top, a_mass = _shifted_mass(a)
    if isinstance(b, ProductTable):
        b_top, b_mass = b.top, b.mass
        b = b.values
    else:
        b_top, b_mass = _right_mass(b)
    mass = a_mass @ b_mass
    if mass.is_cuda:
        from dre.circuit._cuda_product import FinishProduct

        # Multiplying the per-value limit in the kernel lets one specialization serve the tile.
        return FinishProduct.apply(a, b, a_top, b_top, mass, product_limit(1, a.dtype))

    return _FinishProduct.apply(a, b, a_top, b_top, mass, product_limit(a.shape[-1], a.dtype))


def segment_offsets(sorted_index: torch.Tensor, outputs: int) -> torch.Tensor:
    """Starts of contiguous groups in sorted_index (empty groups have length zero)."""
    return torch.searchsorted(sorted_index, torch.arange(outputs + 1, device=sorted_index.device))


def segment_log_sum(rows: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """One log sum per segment of `[entries, width]`, visiting entries in order."""
    if not rows.numel():
        return rows.new_full((len(offsets) - 1, rows.shape[1]), NEG_INF)
    top = finite(torch.segment_reduce(rows.detach(), "max", offsets=offsets, unsafe=True))
    owner = torch.repeat_interleave(offsets.diff(), output_size=rows.shape[0])
    mass = torch.segment_reduce((rows - top[owner]).exp(), "sum", offsets=offsets, unsafe=True)
    return safe_log(mass) + top


def scatter_log_sum(rows: torch.Tensor, index: torch.Tensor, outputs: int) -> torch.Tensor:
    """Group rows by index and sum them in input order without floating atomics."""
    sorted_index, order = index.sort(stable=True)
    return segment_log_sum(rows[order], segment_offsets(sorted_index, outputs))


def sum_rows(rows: torch.Tensor, index: torch.Tensor, outputs: int) -> torch.Tensor:
    """Indexed sums in input order; small touched sets do not scan a large destination."""
    if not index.numel():
        return rows.new_zeros((outputs, *rows.shape[1:]))
    sorted_index, order = index.sort(stable=True)
    values = rows[order].unsqueeze(-1) if rows.ndim == 1 else rows[order].flatten(1)
    if outputs > len(index):
        used, lengths = sorted_index.unique_consecutive(return_counts=True)
        summed = torch.segment_reduce(values, "sum", lengths=lengths, unsafe=True)
        result = summed.new_zeros(outputs, summed.shape[1]).index_copy(0, used, summed)
    else:
        offsets = segment_offsets(sorted_index, outputs)
        result = torch.segment_reduce(values, "sum", offsets=offsets, unsafe=True)
    return result.reshape(outputs, *rows.shape[1:])


class _TakeRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, index):
        ctx.save_for_backward(index.flatten())
        ctx.index_ndim = index.ndim
        ctx.count = len(rows)
        return rows[index]

    @staticmethod
    def backward(ctx, gradient):
        index, = ctx.saved_tensors
        rows = gradient.reshape(len(index), *gradient.shape[ctx.index_ndim:])
        return sum_rows(rows, index, ctx.count), None


def take_rows(values: torch.Tensor, *coordinates: torch.Tensor) -> torch.Tensor:
    """Gather nonnegative leading coordinates with a fixed-order adjoint for repeated indices."""
    if not torch.is_grad_enabled() or not values.requires_grad:
        return values[coordinates]
    dims = len(coordinates)
    index = coordinates[0]
    for dim, other in enumerate(coordinates[1:], 1):
        index = index * values.shape[dim] + other
    return _TakeRows.apply(values.flatten(0, dims - 1), index)
