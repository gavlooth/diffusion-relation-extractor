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


@tr.jit
def _shift_mass(X, TOP, MASS, rows, sx0, sx1, sx2, sm0, sm1, sm2,
                VALUES: tl.constexpr, R: tl.constexpr, V: tl.constexpr):
    batch = tl.program_id(1)
    row = tl.program_id(0) * R + tl.arange(0, R)
    v = tl.arange(0, V)
    valid = (row[:, None] < rows) & (v[None, :] < VALUES)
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
                   VALUES: tl.constexpr, V: tl.constexpr):
    v = tl.arange(0, V)
    valid = repair[:, None] & (v[None, :] < VALUES)
    a = tl.load(A + batch * sa0 + row * sa1 + v[None, :] * sa2, valid, other=-float('inf'))
    b = tl.load(B + table * sb0 + v[None, :] * sb1 + column[:, None] * sb2, valid, other=-float('inf'))
    score = a + b
    top = tl.reduce(score, 1, _max_with_nan)
    shift = tl.where(tl.abs(top) == float('inf'), 0., top)
    weights = libdevice.exp(score - shift[:, None])
    return weights, tl.sum(weights, 1), shift, valid


@tr.jit
def _finish(A, B, ATOP, BTOP, MASS, OUT, DY, DMASS, DA, DB,
            rows, columns, sa0, sa1, sa2, sb0, sb1, sb2, sy0, sy1, sy2,
            VALUES: tl.constexpr, LIMIT: tl.constexpr, CEILING: tl.constexpr,
            SHARED: tl.constexpr, ADJOINT: tl.constexpr, LEFT: tl.constexpr, RIGHT: tl.constexpr,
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
    unsafe = mass <= tl.full((), LIMIT, mass.dtype)
    if ADJOINT:
        dy = tl.load(DY + batch * sy0 + row * sy1 + column * sy2, in_range, other=0.)
        unsafe |= tl.abs(dy) > tl.full((), CEILING, mass.dtype) * mass
        safe = present & ~unsafe
        adjoint = libdevice.div_rn(dy, tl.where(safe, mass, 1.))
        tl.store(DMASS + output, tl.where(safe, adjoint, 0.), in_range)
    else:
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
                w, total, top, valid = _repair_scores(A, B, batch, table, row, c, repair,
                                                    sa0, sa1, sa2, sb0, sb1, sb2, VALUES, V)
                if ADJOINT:
                    grad = tl.gather(dy, i, 0)
                    empty = total <= 0
                    scale = libdevice.div_rn(tl.where(empty, 0., grad), tl.where(empty, 1., total))
                    grad = w * scale[:, None]
                    v = tl.arange(0, V)
                    if LEFT:
                        # Sum contributions from repaired columns in this tile before the atomic.
                        tl.atomic_add(DA + (batch * rows + row) * VALUES + v, tl.sum(grad, 0), v < VALUES,
                                      sem='relaxed')
                    if RIGHT:
                        offset = (table * VALUES + v[None, :]) * columns + c[:, None]
                        tl.atomic_add(DB + offset, grad, valid, sem='relaxed')
                else:
                    index = (batch * rows + row) * columns + c
                    tl.store(OUT + index, libdevice.log(total) + top, repair)


class FinishProduct(torch.autograd.Function):
    """Use the matmul adjoint for ordinary outputs and log-sum weights for repairs."""

    @staticmethod
    def _launch(a, b, a_top, b_top, mass, limit, out, dy, dm, da, db):
        batches, rows, columns = mass.shape
        if not mass.numel():
            return
        values = a.shape[-1]
        v = tr.next_power_of_2(values)
        t = 32
        r = min(t, max(1, 1024 // v))
        ceiling = adjoint_ceiling(a, b, columns) if dy is not None else 0.
        _finish[(tr.cdiv(columns, t), rows, batches)](
            a, b, a_top, b_top, mass, out, dy, dm, da, db,
            rows, columns, *a.stride(), *b.stride(), *(dy.stride() if dy is not None else (0, 0, 0)),
            values, limit, ceiling, b.shape[0] == 1, dy is not None, da is not None, db is not None, t, r, v,
            enable_fp_fusion=False)

    @staticmethod
    def forward(ctx, a, b, a_top, b_top, mass, limit):
        out = torch.empty_like(mass)
        FinishProduct._launch(a, b, a_top, b_top, mass, limit, out, None, None, None, None)
        ctx.save_for_backward(a, b, a_top, b_top, mass)
        ctx.limit = limit
        return out

    @staticmethod
    def backward(ctx, dy):
        a, b, a_top, b_top, mass = ctx.saved_tensors
        dm = torch.empty_like(mass)
        da = torch.zeros(a.shape, dtype=a.dtype, device=a.device) if ctx.needs_input_grad[0] else None
        db = torch.zeros(b.shape, dtype=b.dtype, device=b.device) if ctx.needs_input_grad[1] else None
        FinishProduct._launch(a, b, a_top, b_top, mass, ctx.limit, None, dy, dm, da, db)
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
