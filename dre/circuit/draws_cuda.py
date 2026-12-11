"""CUDA kernels for ordered circuit draws. Each block walks one document backwards.

The draw plan has seven integers per cell: a half-open range of program rows
followed by the five plain leaf codes. Each program row stores the three
half-open entry ranges in relation, subject, object order.

The kernel returns one validity bit per document followed by (leaf code,
state, slot-local uniform index) for each field. EMPTY marks the slot with -1.
An unrestricted keyed end integrates to one; any restricted end leaf already
contains the mass at its fixed start key. Both use the same path kernel and
uniform offsets. The value draw reads the end state after selecting its start.
"""

import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice as lib


@tr.jit
def _log_total(w):
    peak = tl.max(w, -1)
    center = tl.where(peak == -float('inf'), 0., peak)
    return center + lib.log(tl.sum(lib.exp(w - tl.expand_dims(center, -1)), -1))


@tr.jit
def _scan(w, u, total, prefix, i):
    cdf = tl.cumsum(lib.exp(w - tl.where(tl.abs(total) < float('inf'), total, 0.))) + prefix
    hit = tl.min(tl.where(u < cdf, i, 2147483647), 0)
    last = tl.max(tl.where(tl.abs(w) < float('inf'), i, -1), 0)
    return hit, last, tl.max(cdf, 0)


@tr.jit
def _draw(w, u, i):
    total = _log_total(w)
    hit, last, _ = _scan(w, u, total, 0., i)
    return tl.maximum(0, tl.where(hit == 2147483647, last, hit)), tl.abs(total) < float('inf')


@tr.jit
def _draw_range(ptr, begin, end, stride: tl.constexpr, u, TILE: tl.constexpr):
    i = tl.arange(0, TILE)
    n = end - begin
    if n <= TILE:
        w = tl.load(ptr + (begin + i) * stride, i < n, -float('inf')).to(tl.float64)
        idx, ok = _draw(w, u, i)
    else:
        peak = tl.full((), -float('inf'), tl.float64)
        for start in range(0, n, TILE):
            at = start + i
            w = tl.load(ptr + (begin + at) * stride, at < n, -float('inf')).to(tl.float64)
            peak = tl.maximum(peak, tl.max(w, 0))
        center = tl.where(peak == -float('inf'), 0., peak)
        mass = tl.full((), 0., tl.float64)
        for start in range(0, n, TILE):
            at = start + i
            w = tl.load(ptr + (begin + at) * stride, at < n, -float('inf')).to(tl.float64)
            mass += tl.sum(lib.exp(w - center), 0)
        total = center + lib.log(mass)
        ok = tl.abs(total) < float('inf')
        prefix = tl.full((), 0., tl.float64)
        hit = 2147483647
        last = -1
        start = 0
        while (start < n) & (hit == 2147483647):
            at = start + i
            w = tl.load(ptr + (begin + at) * stride, at < n, -float('inf')).to(tl.float64)
            hit, local_last, prefix = _scan(w, u, total, prefix, at)
            last = tl.maximum(last, local_last)
            start += TILE
        idx = tl.maximum(0, tl.where(hit == 2147483647, last, hit))
    return begin + idx, ok


@tr.jit
def _categorical(Weights, Uniforms, Result, columns, row_stride, col_stride: tl.constexpr, uniform_stride,
                 TILE: tl.constexpr):
    row = tl.program_id(0)
    u = tl.load(Uniforms + row * uniform_stride)
    index, valid = _draw_range(Weights + row * row_stride, 0, columns, col_stride, u, TILE)
    tl.store(Result + row, tl.where(valid, index, -1))

def categorical(weights, uniforms):
    """One fused FP64 CDF per row; the negative index denotes an impossible event."""
    rows, columns = weights.shape
    result = torch.empty(rows, dtype=torch.int32, device=weights.device)
    if rows:
        _categorical[(rows,)](weights, uniforms, result, columns, *weights.stride(), uniforms.stride(0),
                              min(1024, tr.next_power_of_2(columns)), enable_fp_fusion=False)
    return result


@tr.jit
def _edge(Weights, Gates, Norms, root, s, edge: tl.constexpr, S: tl.constexpr, G: tl.constexpr,
          GATE_EDGE: tl.constexpr):
    width: tl.constexpr = S // G
    if edge == 0:  # column into the already sampled root
        f = s
        t = root
    else:  # row from the already sampled parent
        f = root
        t = s
    norm = tl.load(Norms + edge * S + f, f < S, 0.)
    gate = tl.load(Gates + edge * GATE_EDGE + (f // width) * G + (t // width), s < S, 0.)
    w = tl.load(Weights + (edge * S + f) * S + t, s < S, 0.)
    dtype: tl.constexpr = Norms.dtype.element_ty
    w = (w + gate).to(dtype) - tl.where(tl.abs(norm) < float('inf'), norm, 0.)
    return tl.where((s < S) & (tl.abs(norm) != float('inf')), w.to(dtype), -float('inf')).to(tl.float64)


@tr.jit
def _role_entry(Tails, Scratch, edge, U, begin, end, s, S: tl.constexpr, TILE: tl.constexpr):
    i = tl.arange(0, TILE)
    if end - begin <= TILE:
        at = begin + i
        tail = tl.load(Tails + at[:, None] * S + s[None, :], (at[:, None] < end) & (s[None, :] < S),
                       -float('inf')).to(tl.float64)
        pick, ok = _draw(_log_total(tail + edge[None, :]), U, i)
        pick += begin
    else:
        for base in range(begin, end, TILE):
            at = base + i
            tail = tl.load(Tails + at[:, None] * S + s[None, :], (at[:, None] < end) & (s[None, :] < S),
                           -float('inf')).to(tl.float64)
            tl.store(Scratch + at, _log_total(tail + edge[None, :]), at < end)
        tl.debug_barrier()
        pick, ok = _draw_range(Scratch, begin, end, 1, U, TILE)
    return pick, ok


@tr.jit
def _store_path(Path, code, state, cursor, field: tl.constexpr):
    tl.store(Path + 3 * field, code)
    tl.store(Path + 3 * field + 1, state)
    tl.store(Path + 3 * field + 2, cursor)


@tr.jit
def _role(Weights, Gates, Norms, root, U, cursor, s, Path, Plan, Cell, row,
          Tails, Ends, ProgramTails, ProgramEnds, Scratch, has_program,
          EntrySpecs, RowData, FIRST: tl.constexpr, S: tl.constexpr, G: tl.constexpr,
          GATE_EDGE: tl.constexpr, HAS_PROGRAM: tl.constexpr, TILE: tl.constexpr):
    edge = _edge(Weights, Gates, Norms, root, s, FIRST, S, G, GATE_EDGE)
    spec_a = tl.load(Cell + 2 + FIRST)
    spec_b = tl.load(Cell + 3 + FIRST)
    tail = tl.load(Tails + s, s < S, -float('inf')).to(tl.float64)
    end_leaf = tl.load(Ends + s, s < S, -float('inf')).to(tl.float64)
    ok = tl.full((), True, tl.int1)
    if HAS_PROGRAM:
        if has_program:
            begin = tl.load(Plan + RowData + row * 6 + FIRST + 1)
            end = tl.load(Plan + RowData + row * 6 + FIRST + 2)
            pick, ok = _role_entry(ProgramTails, Scratch, edge, tl.load(U + cursor), begin, end, s, S, TILE)
            spec_a = tl.load(Plan + EntrySpecs + 2 * pick, end > begin, 0)
            spec_b = tl.load(Plan + EntrySpecs + 2 * pick + 1, end > begin, 0)
            tail = tl.load(ProgramTails + pick * S + s, (s < S) & (end > begin), -float('inf')).to(tl.float64)
            end_leaf = tl.load(ProgramEnds + pick * S + s, (s < S) & (end > begin), -float('inf')).to(tl.float64)
    start, start_ok = _draw(edge + tail, tl.load(U + cursor + 1), s)
    cursor += 2
    _store_path(Path, spec_a, start, cursor, FIRST)
    cursor += spec_a % 3
    stop_at = cursor
    cursor += spec_b % 3
    edge = _edge(Weights, Gates, Norms, start, s, FIRST + 1, S, G, GATE_EDGE)
    stop, stop_ok = _draw(edge + end_leaf, tl.load(U + cursor), s)
    _store_path(Path, spec_b, stop, stop_at, FIRST + 1)
    return cursor + 1, ok & start_ok & stop_ok


@tr.jit(do_not_specialize=['slots', 'count_data', 'row_data', 'relation_specs', 'subject_specs', 'object_specs'])
def _paths(Plan, U, Out, Path, Pos, Empty, Weights, Gates, Norms, SubTail, ObjTail, SubEnd, ObjEnd,
           Mass, Relation, SubProgramTail, ObjProgramTail, SubProgramEnd, ObjProgramEnd, SubScratch, ObjScratch,
           slots, count_data, row_data, relation_specs, subject_specs, object_specs,
           S: tl.constexpr, G: tl.constexpr, GATE_SLOT: tl.constexpr, GATE_EDGE: tl.constexpr,
           HAS_PROGRAM: tl.constexpr, STATE_TILE: tl.constexpr, ENTRY_TILE: tl.constexpr):
    d = tl.program_id(0)
    count = tl.load(Plan + count_data + d)
    s = tl.arange(0, STATE_TILE)
    u = U + d * (slots * 24 + 1)
    path = Path + d * (slots * 15 + 1)
    good = tl.full((), True, tl.int1)
    if count > 0:
        out = Out + d * slots * S
        w = tl.load(out + (count - 1) * S + s, s < S, -float('inf')).to(tl.float64)
        root, good = _draw(w, tl.load(u), s)
        for q in range(count - 1, -1, -1):
            cell_id = d * slots + q
            cell = Plan + cell_id * 7
            at = cell_id * S
            slot_path = path + 1 + q * 15
            gates = Gates + cell_id * GATE_SLOT
            norms = Norms + cell_id * 5 * S
            q_u = u + 1 + q * 24
            bits = tl.arange(0, 2)
            p = tl.load(Pos + at + root)
            e = tl.load(Empty + at + root)
            branch, branch_ok = _draw(tl.where(bits == 0, p, e).to(tl.float64), tl.load(q_u), bits)
            good &= branch_ok
            cursor = 1
            if branch == 0:
                has_program = tl.full((), False, tl.int1)
                row = 0
                if HAS_PROGRAM:
                    begin = tl.load(cell)
                    end = tl.load(cell + 1)
                    has_program = end > begin
                    if has_program:
                        row, ok = _draw_range(Mass + root, begin, end, S, tl.load(q_u + cursor), ENTRY_TILE)
                        good &= ok
                cursor += 1  # positive slots always reserve the program-row uniform
                cursor, ok = _role(Weights, gates, norms, root, q_u, cursor, s, slot_path, Plan, cell, row,
                                   ObjTail + at, ObjEnd + at, ObjProgramTail, ObjProgramEnd, ObjScratch, has_program,
                                   object_specs, row_data, 3, S, G, GATE_EDGE, HAS_PROGRAM, ENTRY_TILE)
                good &= ok
                cursor, ok = _role(Weights, gates, norms, root, q_u, cursor, s, slot_path, Plan, cell, row,
                                   SubTail + at, SubEnd + at, SubProgramTail, SubProgramEnd, SubScratch, has_program,
                                   subject_specs, row_data, 1, S, G, GATE_EDGE, HAS_PROGRAM, ENTRY_TILE)
                good &= ok
                code = tl.load(cell + 2)
                if HAS_PROGRAM:
                    if has_program:
                        begin = tl.load(Plan + row_data + row * 6)
                        end = tl.load(Plan + row_data + row * 6 + 1)
                        pick, ok = _draw_range(Relation + root, begin, end, S, tl.load(q_u + cursor), ENTRY_TILE)
                        code = tl.load(Plan + relation_specs + pick, end > begin, 0)
                        good &= ok
                cursor += 1  # relation-entry uniform, including a plain slot
                _store_path(slot_path, code, root, cursor, 0)
                cursor += code % 3
            else:
                i = tl.arange(0, 16)
                tl.store(slot_path + i, -1, i < 15)
            if q > 0:
                previous = tl.load(out + (q - 1) * S + s, s < S, -float('inf')).to(tl.float64)
                edge = _edge(Weights, gates, norms, root, s, 0, S, G, GATE_EDGE)
                root, ok = _draw(previous + edge, tl.load(q_u + cursor), s)
                good &= ok
    # Padded slots are never read by the host; the flag travels with the selected paths.
    tl.store(path, good.to(tl.int32))


def paths(pass_, uniforms, plan, counts_at, rows_at, entry_at):
    call, inputs = pass_.call, pass_.inputs
    programs = inputs.arms['programs']
    out = torch.stack(pass_.forward.out, 1)
    gates = pass_.gated.log.contiguous()
    gate_edges, gate_area = gates.shape[2], call.groups ** 2
    states, slots = call.states, call.slots
    path = torch.empty((call.documents, 1 + 15 * slots), dtype=torch.int32, device=call.device)
    tails = [tail.contiguous() for tail in inputs.arms['tails']]
    ends = [inputs.leaves[i].contiguous() for i in (2, 4)]
    if programs is None:
        # These pointers are not used in the ordinary-product specialization.
        values = (out,) * 8
    else:
        scratch = [torch.empty(part.shape[0], dtype=torch.float64, device=call.device) for part in programs.tails]
        values = (programs.masses, programs.relation_leaves, *programs.tails, *programs.ends, *scratch)
    _paths[(call.documents,)](plan, uniforms, out, path, inputs.positive.contiguous(), inputs.empty.contiguous(),
                             pass_.transfer.weights.contiguous(), gates, pass_.gated.norm.contiguous(),
                             *tails, *ends, *values, slots, counts_at, rows_at, *entry_at,
                             states, call.groups, gate_edges * gate_area, gate_area if gate_edges == 5 else 0,
                             programs is not None, tr.next_power_of_2(states), 16, num_warps=4, enable_fp_fusion=False)
    return path
