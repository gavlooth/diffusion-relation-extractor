"""Shifted log-space contractions and gated Transfer messages on CUDA.

The central product still uses PyTorch matmul. The kernels around it restore
the shifts and repair individual outputs on the device, without a host read
or a gathered table of all unsafe products.
"""

import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice

from dre.circuit.log_space import adjoint_ceiling


@tr.jit
def _max_with_nan(x, y):
    return tl.maximum(x, y, propagate_nan=tl.PropagateNan.ALL)


@tr.jit(do_not_specialize=["values"])
def _shift_mass(X, TOP, MASS, rows, sx0, sx1, sx2, sm0, sm1, sm2,
                values, R: tl.constexpr, V: tl.constexpr):
    batch = tl.program_id(1)
    row = tl.program_id(0) * R + tl.arange(0, R)
    v = tl.arange(0, V)
    valid = (row[:, None] < rows) & (v[None, :] < values)
    x = tl.load(X + batch * sx0 + row[:, None] * sx1 + v[None, :] * sx2, valid, other=-float('inf'))
    top = tl.reduce(x, 1, _max_with_nan)
    shift = tl.where(tl.abs(top) == float('inf'), 0., top)
    mass = libdevice.exp(x - shift[:, None])
    tl.store(TOP + batch * rows + row, top, row < rows)
    tl.store(MASS + batch * sm0 + row[:, None] * sm1 + v[None, :] * sm2, mass, valid)


class ShiftedMass(torch.autograd.Function):
    """Reduce and exponentiate in one pass, treating the shift as constant."""

    @staticmethod
    def forward(ctx, x):
        batches, rows, values = x.shape
        top = x.new_empty((batches, rows, 1))
        mass = torch.empty_like(x)
        if top.numel():
            v = tr.next_power_of_2(values)
            r = min(32, max(1, 2048 // v))
            _shift_mass[(tr.cdiv(rows, r), batches)](x, top, mass, rows, *x.stride(), *mass.stride(), values, r, v)
        ctx.mark_non_differentiable(top)
        ctx.save_for_backward(mass)
        return top, mass

    @staticmethod
    def backward(ctx, gradient_top, gradient_mass):
        (mass,) = ctx.saved_tensors
        return gradient_mass * mass


@tr.jit
def _repair_scores(A, B, batch, table, row, column, repair, sa0, sa1, sa2, sb0, sb1, sb2,
                   values, V: tl.constexpr):
    v = tl.arange(0, V)
    valid = repair[:, None] & (v[None, :] < values)
    a = tl.load(A + batch * sa0 + row * sa1 + v[None, :] * sa2, valid, other=-float('inf'))
    b = tl.load(B + table * sb0 + v[None, :] * sb1 + column * sb2, valid, other=-float('inf'))
    score = a + b
    top = tl.reduce(score, 1, _max_with_nan)
    shift = tl.where(tl.abs(top) == float('inf'), 0., top)
    weights = libdevice.exp(score - shift[:, None])
    return weights, tl.sum(weights, 1), shift


@tr.jit(do_not_specialize=["values"])
def _finish(A, B, ATOP, BTOP, MASS, OUT, rows, columns, sa0, sa1, sa2, sb0, sb1, sb2,
            values, LIMIT_PER_VALUE: tl.constexpr, SHARED: tl.constexpr,
            T: tl.constexpr, R: tl.constexpr, V: tl.constexpr):
    batch = tl.program_id(2)
    table = 0 if SHARED else batch
    row = tl.program_id(1)
    column0 = tl.program_id(0) * T
    column = column0 + tl.arange(0, T)
    in_range = column < columns
    output = (batch * rows + row) * columns + column
    a_top = tl.load(ATOP + batch * rows + row)
    b_top = tl.load(BTOP + table * columns + column, in_range, other=-float('inf'))
    mass = tl.load(MASS + output, in_range, other=0.)
    present = (a_top != -float('inf')) & (b_top != -float('inf'))
    unsafe = mass <= tl.full((), LIMIT_PER_VALUE, mass.dtype) * values
    invalid = (a_top != a_top) | (b_top != b_top) | (mass != mass)
    value = (libdevice.log(mass) + a_top) + b_top
    tl.store(OUT + output, tl.where(invalid, float('nan'), tl.where(present & ~unsafe, value, -float('inf'))),
             in_range)

    needs_repair = present & unsafe
    if tl.sum(needs_repair.to(tl.int32), 0) > 0:
        for start in range(0, T, R):
            i = start + tl.arange(0, R)
            repair = tl.gather(needs_repair, i, 0)
            if tl.sum(repair.to(tl.int32), 0) > 0:
                c = column0 + i
                _, total, top = _repair_scores(A, B, batch, table, row, c[:, None], repair,
                                              sa0, sa1, sa2, sb0, sb1, sb2, values, V)
                index = (batch * rows + row) * columns + c
                tl.store(OUT + index, libdevice.log(total) + top, repair)


@tr.jit(do_not_specialize=["values"])
def _mass_adjoint(ATOP, BTOP, MASS, DY, DMASS, REPAIR, count, rows, columns, sy0, sy1, sy2,
                  values, LIMIT_PER_VALUE: tl.constexpr, CEILING: tl.constexpr,
                  SHARED: tl.constexpr, T: tl.constexpr):
    i = tl.program_id(0) * T + tl.arange(0, T)
    batch = i // (rows * columns)
    row, column = i // columns % rows, i % columns
    table = 0 if SHARED else batch
    valid = i < count
    a_top = tl.load(ATOP + i // columns, valid, other=-float('inf'))
    b_top = tl.load(BTOP + table * columns + column, valid, other=-float('inf'))
    mass = tl.load(MASS + i, valid, other=0.)
    dy = tl.load(DY + batch * sy0 + row * sy1 + column * sy2, valid, other=0.)
    present = (a_top != -float('inf')) & (b_top != -float('inf'))
    limit = tl.full((), LIMIT_PER_VALUE, mass.dtype) * values
    unsafe = (mass <= limit) | (tl.abs(dy) > tl.full((), CEILING, mass.dtype) * mass)
    safe = present & ~unsafe
    adjoint = libdevice.div_rn(dy, tl.where(safe, mass, 1.))
    tl.store(DMASS + i, tl.where(safe, adjoint, 0.), valid)
    tl.store(REPAIR + i, present & unsafe, valid)


@tr.jit(do_not_specialize=["values"])
def _repair_adjoint(A, B, DY, REPAIR, OUT, rows, columns, contributors,
                    sa0, sa1, sa2, sb0, sb1, sb2, sy0, sy1, sy2,
                    values, LEFT: tl.constexpr, SHARED: tl.constexpr,
                    T: tl.constexpr, R: tl.constexpr, V: tl.constexpr):
    # A block owns one left row or one right column across all its contributing outputs.
    # In a shared table, the right reduction traverses batches then rows.
    index, group = tl.program_id(0), tl.program_id(1)
    table = 0 if SHARED else group
    if LEFT:
        base, stride = (group * rows + index) * columns, 1
    else:
        base, stride = table * rows * columns + index, columns
    v = tl.arange(0, V)
    dtype: tl.constexpr = tl.float64 if A.dtype.element_ty == tl.float64 else tl.float32
    gradient = tl.full((V,), 0., dtype)
    for start in range(0, contributors, T):
        tile = start + tl.arange(0, T)
        needs_repair = tl.load(REPAIR + base + tile * stride, tile < contributors, other=False)
        if tl.sum(needs_repair.to(tl.int32), 0) > 0:
            for block in range(0, T, R):
                i = block + tl.arange(0, R)
                repair = tl.gather(needs_repair, i, 0)
                if tl.sum(repair.to(tl.int32), 0) > 0:
                    at = start + i
                    if LEFT:
                        batch, row, column = group, index, at
                    else:
                        batch = at // rows if SHARED else group
                        row, column = at % rows, index
                    dy = tl.load(DY + batch * sy0 + row * sy1 + column * sy2, repair, other=0.)
                    weights, total, _ = _repair_scores(
                        A, B, batch[:, None] if not LEFT and SHARED else batch, table,
                        row if LEFT else row[:, None], column[:, None] if LEFT else column,
                        repair, sa0, sa1, sa2, sb0, sb1, sb2, values, V)
                    empty = total <= 0
                    scale = libdevice.div_rn(tl.where(empty, 0., dy), tl.where(empty, 1., total))
                    gradient += tl.sum(weights * scale[:, None], 0)
    width = rows if LEFT else columns
    tl.store(OUT + (group * width + index) * values + v, gradient, v < values)


class FinishProduct(torch.autograd.Function):
    """Use the matmul adjoint for ordinary outputs and log-sum weights for repairs."""

    @staticmethod
    def _repair_tiles(values):
        v = tr.next_power_of_2(values)
        t = 32
        return t, min(t, max(1, 1024 // v)), v

    @staticmethod
    def forward(ctx, a, b, a_top, b_top, mass, limit_per_value):
        a_top, b_top, mass = a_top.contiguous(), b_top.contiguous(), mass.contiguous()
        out = torch.empty_like(mass)
        batches, rows, columns = mass.shape
        if mass.numel():
            values = a.shape[-1]
            t, r, v = FinishProduct._repair_tiles(values)
            _finish[(tr.cdiv(columns, t), rows, batches)](
                a, b, a_top, b_top, mass, out, rows, columns, *a.stride(), *b.stride(),
                values, limit_per_value, b.shape[0] == 1, t, r, v, enable_fp_fusion=False)
        ctx.save_for_backward(a, b, a_top, b_top, mass)
        ctx.limit_per_value = limit_per_value
        return out

    @staticmethod
    def backward(ctx, dy):
        a, b, a_top, b_top, mass = ctx.saved_tensors
        dm = torch.empty_like(mass)
        left, right = ctx.needs_input_grad[:2]
        if not mass.numel():
            return torch.zeros_like(a) if left else None, torch.zeros_like(b) if right else None, None, None, dm, None
        batches, rows, columns = mass.shape
        values = a.shape[-1]
        tables = b.shape[0]
        shared = tables == 1
        repair = torch.empty(mass.shape, dtype=torch.bool, device=mass.device)
        _mass_adjoint[(tr.cdiv(mass.numel(), 256),)](
            a_top, b_top, mass, dy, dm, repair, mass.numel(), rows, columns, *dy.stride(),
            values, ctx.limit_per_value, adjoint_ceiling(a, b, columns), shared, 256, enable_fp_fusion=False)
        t, r, v = FinishProduct._repair_tiles(values)
        strides = (*a.stride(), *b.stride(), *dy.stride())
        da = db = None
        if left:
            da = a.new_empty(a.shape)
            _repair_adjoint[(rows, batches)](
                a, b, dy, repair, da, rows, columns, columns, *strides,
                values, True, shared, t, r, v, enable_fp_fusion=False)
        if right:
            db = b.new_empty((tables, columns, values))
            _repair_adjoint[(columns, tables)](
                a, b, dy, repair, db, rows, columns, batches * rows if shared else rows, *strides,
                values, False, shared, t, r, v, enable_fp_fusion=False)
            db = db.transpose(1, 2)
        return da, db, None, None, dm, None


@tr.jit
def _gated_weights(P, GATES, WEIGHTS, SHIFT, TOTAL, DY, rows, states, sg0, sg1, sg2, sy0, sy1,
                   GROUPS: tl.constexpr, WIDTH: tl.constexpr, BACKWARD_EDGE: tl.constexpr,
                   ADJOINT: tl.constexpr, G: tl.constexpr, T: tl.constexpr):
    row, group, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i = tile * T + tl.arange(0, T)
    g = tl.arange(0, G)
    state = group * WIDTH + i
    valid = (g[:, None] < GROUPS) & (i[None, :] < WIDTH)
    p = (g[:, None] * rows + row) * states + state[None, :]
    if BACKWARD_EDGE:
        gate = row * sg0 + group * sg1 + g * sg2
    else:
        gate = row * sg0 + g * sg1 + group * sg2
    value = tl.load(P + p, valid, other=-float('inf'))
    bias = tl.load(GATES + gate, g < GROUPS, other=0.)
    score = value + bias[:, None]
    top = tl.reduce(score, 0, _max_with_nan)
    shift = tl.where(tl.abs(top) == float('inf'), 0., top)
    weights = libdevice.exp(score - shift[None, :])
    output = row * states + state
    if ADJOINT:
        total = tl.load(TOTAL + output, i < WIDTH, other=0.)
        upstream = tl.load(DY + row * sy0 + state * sy1, i < WIDTH, other=0.)
        empty = total <= 0
        scale = libdevice.div_rn(tl.where(empty, 0., upstream), tl.where(empty, 1., total))
        weights *= scale[None, :]
    else:
        tl.store(SHIFT + output, shift, i < WIDTH)
    tl.store(WEIGHTS + p, weights, valid)


@tr.jit
def _unshift_log(TOTAL, SHIFT, OUT, count, T: tl.constexpr):
    i = tl.program_id(0) * T + tl.arange(0, T)
    total = tl.load(TOTAL + i, i < count, other=0.)
    shift = tl.load(SHIFT + i, i < count, other=0.)
    tl.store(OUT + i, libdevice.log(total) + shift, i < count)


class GatedSum(torch.autograd.Function):
    """Reduce Transfer groups without expanding each gate across all its states."""

    @staticmethod
    def _launch(partial, gates, backward_edge, weights, shift, total=None, dy=None):
        groups, rows, states = partial.shape
        width = states // groups
        tile = min(tr.next_power_of_2(width), 32)
        _gated_weights[(rows, groups, tr.cdiv(width, tile))](
            partial, gates, weights, shift, total, dy, rows, states, *gates.stride(),
            *(dy.stride() if dy is not None else (0, 0)), groups, width, backward_edge,
            dy is not None, tr.next_power_of_2(groups), tile, enable_fp_fusion=False,
        )

    @staticmethod
    def forward(ctx, partial, gates, backward_edge):
        partial = partial.contiguous()
        _, rows, states = partial.shape
        weights = torch.empty_like(partial)
        shift = partial.new_empty((rows, states))
        GatedSum._launch(partial, gates, backward_edge, weights, shift)
        # Keep the native sum's reduction order: the tiny resulting differences
        # otherwise propagate through every subsequent transition in the chain.
        total = weights.sum(0)
        out = torch.empty_like(total)
        _unshift_log[(tr.cdiv(total.numel(), 256),)](total, shift, out, total.numel(), 256)
        ctx.save_for_backward(partial, gates, total)
        ctx.backward_edge = backward_edge
        return out

    @staticmethod
    def backward(ctx, dy):
        partial, gates, total = ctx.saved_tensors
        groups, rows, states = partial.shape
        dp = torch.empty_like(partial)
        GatedSum._launch(partial, gates, ctx.backward_edge, dp, None, total, dy)
        dg = None
        if ctx.needs_input_grad[1]:
            dg = dp.reshape(groups, rows, groups, states // groups).sum(-1).transpose(0, 1)
            if ctx.backward_edge:
                dg = dg.transpose(1, 2)
        return dp if ctx.needs_input_grad[0] else None, dg, None


# Keep these below the existing kernels so their Triton cache keys retain their source line numbers.
@tr.jit
def _subtract_normaliser(Message, Norm, Out, STATES: tl.constexpr,
                         message_row_stride, message_state_stride: tl.constexpr,
                         norm_row_stride, norm_state_stride: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    state = tl.program_id(1) * TILE + tl.arange(0, TILE)
    valid = state < STATES
    value = tl.load(Message + row * message_row_stride + state * message_state_stride, valid, 0.)
    norm = tl.load(Norm + row * norm_row_stride + state * norm_state_stride, valid, 0.)
    infinite = tl.abs(norm) == float("inf")
    adjusted = value - tl.where(infinite, 0., norm)
    tl.store(Out + row * STATES + state, tl.where(infinite & (value == value), -float("inf"), adjusted), valid)


def subtract_normaliser(message, normaliser):
    """Subtract finite transition normalisers while preserving invalid and impossible messages."""
    rows, states = message.shape
    output = torch.empty(message.shape, dtype=message.dtype, device=message.device)
    tile = min(tr.next_power_of_2(states), 256)
    _subtract_normaliser[(rows, tr.cdiv(states, tile))](
        message, normaliser, output, states, *message.stride(), *normaliser.stride(), tile)
    return output


@tr.jit
def _shift_slot(Message, Padded, Emission, Previous, Out, Scale, STATES: tl.constexpr,
                message_row_stride, message_state_stride: tl.constexpr, pad_stride,
                emission_row_stride, emission_state_stride: tl.constexpr,
                previous_row_stride, previous_state_stride: tl.constexpr,
                ADD_EMISSION: tl.constexpr, RESTORE_PADDED: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    state = tl.arange(0, TILE)
    valid = state < STATES
    value = tl.load(Message + row * message_row_stride + state * message_state_stride, valid, -float("inf"))
    if ADD_EMISSION:
        emission = tl.load(Emission + row * emission_row_stride + state * emission_state_stride, valid, 0.)
        value = (value + emission).to(Message.dtype.element_ty)
    peak = tl.reduce(value, 0, _max_with_nan)
    shift = tl.where(tl.abs(peak) == float("inf"), 0., peak)
    centered = value - shift
    padded = tl.load(Padded + row * pad_stride)
    if RESTORE_PADDED:
        previous = tl.load(Previous + row * previous_row_stride + state * previous_state_stride, valid, 0.)
        centered = tl.where(padded, previous, centered)
    tl.store(Out + row * STATES + state, centered, valid)
    tl.store(Scale + row, tl.where(padded, 0., shift))


def shift_slot(message, padded, emission, previous):
    """Center one slot's messages and make a padded step contribute zero scale."""
    rows, states = message.shape
    output = torch.empty(message.shape, dtype=message.dtype, device=message.device)
    scales = message.new_empty(rows)
    emission_strides = emission.stride() if emission is not None else (0, 0)
    previous_strides = previous.stride() if previous is not None else (0, 0)
    _shift_slot[(rows,)](
        message, padded, emission, previous, output, scales, states, *message.stride(), padded.stride(0),
        *emission_strides, *previous_strides, emission is not None, previous is not None, tr.next_power_of_2(states))
    return output, scales
