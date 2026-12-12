"""Exact circuit draws, with the recorded stream order preserved.

Each document uses the last root's uniform first, then the stream at ``1 + 24*q``
for slot q, backwards. Positive branches reserve row, role-entry and relation-entry
uniforms even for a plain slot. Fixed leaves don't consume a value uniform.
"""

from dataclasses import dataclass

import torch

from dre.circuit import programs
from dre.circuit.evidence import RELATION, Point, Points
from dre.circuit.log_space import NEG_INF, finite


def per_document(slots: int) -> int:
    return 1 + 24 * slots


@dataclass
class DocumentSample:
    count: int
    facts: list[list[int]]
    endpoints: list[list[Point]]


@dataclass
class ProposalDraws:
    samples: list[DocumentSample]
    host: list[list[list[int]]]
    device: torch.Tensor


def categorical(weights, uniforms):
    """FP64 inverse CDF; the negative index denotes an impossible event."""
    if weights.is_cuda:
        from dre.circuit import draws_cuda
        return draws_cuda.categorical(weights, uniforms)
    weights = weights.double()
    total = torch.logsumexp(weights, -1)
    valid = torch.isfinite(total)
    cumulative = (weights - finite(total).unsqueeze(-1)).exp().cumsum(-1)
    hit = uniforms.unsqueeze(-1) < cumulative
    first = hit.to(torch.int8).argmax(-1)
    last = weights.shape[-1] - 1 - torch.isfinite(weights).flip(-1).to(torch.int8).argmax(-1)
    return torch.where(valid, torch.where(hit.any(-1), first, last), -1)


_PLAIN = ("tokens", ())


def _spec(leaf):
    kind = leaf[0]
    if kind == "value":
        return ("token", leaf[1])
    if kind == "point":
        return ("point", leaf[1])
    if kind == "plain":
        return _PLAIN
    if kind == "except":
        return ("tokens", tuple(leaf[1]))
    return ("aliases", leaf[1], kind == "except_points")


def _draw_plan(pass_):
    """Host indices for evidence: one range of program rows per cell, one per field group per row.

    The entries keep their order in ProgramEmissions. A leaf code packs its position in `specs`
    and the number of uniforms it consumes (0 for a fixed leaf, otherwise 1 or 2).
    """
    call = pass_.call
    keyed = call.end_band is not None
    cells = [0, 0, 1, 2, 2, 2, 2] * (call.documents * call.slots)
    spec_ids = {_PLAIN: 0}
    specs = [_PLAIN]

    def code(spec, field):
        kind = spec[2][0] if spec[0] == "key" else spec[0]
        size = 0 if kind in ("point", "token") else 1 if field == RELATION else 2
        index = spec_ids.get(spec)
        if index is None:
            index = spec_ids[spec] = len(specs)
            specs.append(spec)
        return 3 * index + size

    for d, (count, evidence) in enumerate(zip(call.counts, pass_.evidence)):
        base = d * call.slots * 7
        for q, fields in enumerate(evidence.fields[:count]):
            at = base + q * 7
            for f, value in enumerate(fields[1:], 1):
                if keyed and f in (2, 4):
                    cells[at + 2 + f] = code(programs.end_event_spec(value), f)
                elif isinstance(value, Points):
                    cells[at + 2 + f] = code(("aliases", value.points, False), f)

    row_ranges = []
    entries = [[], [], []]
    for q, program in enumerate(pass_.inputs.programs):
        if program is None:
            continue
        row_base = len(row_ranges) // 6
        row_ranges.extend([0] * (6 * len(program.row_documents)))
        for row, d in enumerate(program.row_documents, row_base):
            cell = (d * call.slots + q) * 7
            if cells[cell + 1] == 0:
                cells[cell] = row
            cells[cell + 1] = row + 1
        for k, segment in enumerate(program.entries):
            flat = entries[k]
            width = 1 if k == 0 else 2
            col = 2 * k
            entry = 0
            for row in range(len(program.row_documents)):
                dest = (row_base + row) * 6 + col
                row_ranges[dest] = len(flat) // width
                while entry < len(segment) and segment[entry][0] == row:
                    first, second = segment[entry][1:]
                    flat.append(code(_spec(first), 0 if k == 0 else col - 1))
                    if k:
                        if keyed:
                            if second == programs.PLAIN:
                                d = program.row_documents[row]
                                second = programs.end_event_spec(pass_.evidence[d].fields[q][col])
                        else:
                            second = _spec(second)
                        flat.append(code(second, col))
                    entry += 1
                row_ranges[dest + 1] = len(flat) // width
    return cells, row_ranges, entries, specs


def _cpu_paths(pass_, uniforms, cells, rows, entries):
    """CPU traversal of the same sparse document and leaf ranges."""
    call, inputs = pass_.call, pass_.inputs
    programs = inputs.arms["programs"]
    gates, weights = pass_.gated.expanded(), pass_.transfer.weights
    group = torch.arange(call.states) // (call.states // call.groups)
    tails = [tail.reshape(call.documents, call.slots, call.states) for tail in inputs.arms["tails"]]

    for d, count in enumerate(call.counts):
        u = torch.tensor(uniforms[d], dtype=torch.float64)
        path = [None] * count

        def choose(w, at):
            index = int(categorical(w.unsqueeze(0), u[at:at + 1])[0])
            if index < 0:
                raise ValueError("a draw from an impossible event")
            return index

        if count:
            root = choose(pass_.forward.out[count - 1][d], 0)
        for q in reversed(range(count)):
            base = cursor = 1 + 24 * q
            at = (d * call.slots + q) * 7
            row_first, row_last, *codes = cells[at:at + 7]
            scripted = row_first < row_last

            def edge_row(e, origin):
                norm = pass_.gated.norm[d, q, e, origin]
                return (weights[e, origin] + gates[d, q, e, group[origin], group]
                        - finite(norm)).masked_fill(torch.isinf(norm), NEG_INF).double()

            branch = torch.stack((inputs.positive[d, q, root], inputs.empty[d, q, root]))
            positive = choose(branch, cursor) == 0
            cursor += 1
            if positive:
                if scripted:
                    row = row_first + choose(programs.masses[row_first:row_last, root], cursor)
                cursor += 1
                leaf_paths = [None] * 5
                for k in (2, 1):
                    a, b = 2 * k - 1, 2 * k
                    edge = edge_row(a, root)
                    if scripted:
                        begin, end = rows[6 * row + 2 * k:6 * row + 2 * k + 2]
                        candidates = programs.tails[k - 1][begin:end].double()
                        if not len(candidates):
                            raise ValueError("a draw from an impossible event")
                        index = choose(torch.logsumexp(edge + candidates, -1), cursor)
                        tail, end_leaf = candidates[index], programs.ends[k - 1][begin + index]
                        codes[a:b + 1] = entries[k][2 * (begin + index):2 * (begin + index) + 2]
                    else:
                        tail, end_leaf = tails[k - 1][d, q], inputs.leaves[b][d, q]
                    start = choose(edge + tail, cursor + 1)
                    cursor += 2
                    leaf_paths[a] = (codes[a], start, cursor - base)
                    cursor += codes[a] % 3
                    stop_at = cursor
                    cursor += codes[b] % 3
                    stop = choose(end_leaf.double() + edge_row(b, start), cursor)
                    leaf_paths[b] = (codes[b], stop, stop_at - base)
                    cursor += 1
                if scripted:
                    begin, end = rows[6 * row:6 * row + 2]
                    if begin == end:
                        raise ValueError("a draw from an impossible event")
                    codes[0] = entries[0][begin + choose(programs.relation_leaves[begin:end, root], cursor)]
                cursor += 1
                leaf_paths[0] = (codes[0], root, cursor - base)
                cursor += codes[0] % 3
                path[q] = leaf_paths
            if q:
                norm = pass_.gated.norm[d, q, 0]
                col = (weights[0, :, root] + gates[d, q, 0, group, group[root]]
                       - finite(norm)).masked_fill(torch.isinf(norm), NEG_INF)
                root = choose(pass_.forward.out[q - 1][d].double() + col.double(), cursor)
        yield path


def _cuda_paths(pass_, uniforms, cells, rows, entries):
    from dre.circuit.draws_cuda import paths

    call = pass_.call
    counts_at = len(cells)
    cells.extend(call.counts)
    rows_at = len(cells)
    cells.extend(rows)
    entry_at = []
    for segment in entries:
        entry_at.append(len(cells))
        cells.extend(segment)
    plan = torch.tensor(cells, dtype=torch.int32, device=call.device)
    stride = per_document(call.slots)
    u = torch.tensor([row[:stride] + [0.] * max(0, stride - len(row)) for row in uniforms],
                     dtype=torch.float64, device=call.device)
    path = paths(pass_, u, plan, counts_at, rows_at, entry_at)
    # Only the selected specs determine the existing sparse field batch shapes.
    # Keep the latent states and uniform offsets on device for their gathers.
    codes = torch.cat((path[:, :1], path[:, 1::3]), 1).cpu().tolist()
    return codes, (path, u)


@torch.no_grad()
def sample(pass_, uniforms: list[list[float]], *, source=None, width=None):
    """Draw the latent paths, then values; each keyed end uses its sampled start and end state."""
    call = pass_.call
    if len(uniforms) != call.documents:
        raise ValueError("one uniform stream per document")
    if any(len(u) < per_document(count) for u, count in zip(uniforms, call.counts)):
        raise ValueError("too few uniforms for the document")
    inactive = call.classes(1)
    samples = [DocumentSample(0, [[call.no_relation] + [inactive] * 4 for _ in range(count)],
                              [[Point(inactive, 0)] * 4 for _ in range(count)]) for count in call.counts]
    if not call.slots or not call.documents:
        return _host_samples(samples, source, width, call)
    cells, rows, entries, specs = _draw_plan(pass_)
    pending = [[] for _ in pass_.conditioned.banks]
    device_path = None
    if call.device.type == "cuda":
        codes, device_path = _cuda_paths(pass_, uniforms, cells, rows, entries)
        for d, (row, count) in enumerate(zip(codes, call.counts, strict=True)):
            if not row[0]:
                raise ValueError("a draw from an impossible event")
            for q in range(count):
                at = 1 + 5 * q
                if row[at] >= 0:
                    for f, code in enumerate(row[at:at + 5]):
                        pending[f].append((d, q, None, specs[code // 3], code % 3 == 2))
    else:
        for d, path in enumerate(_cpu_paths(pass_, uniforms, cells, rows, entries)):
            for q, leaf_paths in enumerate(path):
                if leaf_paths is None:
                    continue
                base = 1 + 24 * q
                for f, (code, state, first) in enumerate(leaf_paths):
                    first += base
                    second = first + int(code % 3 == 2)
                    pending[f].append((d, q, state, specs[code // 3], (uniforms[d][first], uniforms[d][second])))
    picked = _draw_values(call, pass_.conditioned.banks, pass_.inputs.events, pending, device_path,
                          (samples, width) if source is not None else None)
    if isinstance(picked, ProposalDraws):
        return picked
    for field, (entries, points) in enumerate(zip(pending, picked)):
        for (d, q, _, _, _), point in zip(entries, points):
            samples[d].facts[q][field] = point.token
            if field:
                samples[d].endpoints[q][field - 1] = point
            else:
                samples[d].count += point.token != call.no_relation
    return _host_samples(samples, source, width, call)


def _host_samples(samples, source, width, call):
    if source is None:
        return samples
    host = source.draws(samples, width, call.no_relation)
    return ProposalDraws(samples, host.tolist(), host.to(call.device))


def _draw_values(call, banks, events, pending, path=None, proposals=None):
    """Evaluate the selected values on device and return every field in one copy."""
    keyed = banks[2].keyed
    fields = [None if keyed is not None and f in (2, 4) else _field_values(call, bank, event, f, entries, path)
              for f, (bank, event, entries) in enumerate(zip(banks, events, pending))]
    if keyed is not None:
        fields[2], fields[4] = _keyed_end_values(call, keyed, pending, fields, path)
    if proposals is not None and any(values is not None for _, _, values in fields):
        return _device_proposals(call, pending, fields, *proposals)
    batches = [values for _, _, values in fields if values is not None]
    if batches:
        values = iter(torch.cat(batches).cpu().tolist() if len(batches) > 1 else batches[0].cpu().tolist())
        for points, variable, _ in fields:
            for i in variable:
                token, byte = next(values)
                if token < 0 or byte < 0:
                    raise ValueError("a draw from an impossible event")
                points[i] = Point(token, byte)
    return [points for points, _, _ in fields]


def proposal_boundaries(alias, rows, relations, coords, no_relation):
    """Canonical endpoints, using each document's own inactive ID for EMPTY."""
    tokens, bytes_ = coords.unbind(-1)
    if alias is None:
        return torch.full_like(tokens, -1)
    empty = relations[:, None] == no_relation
    tokens = tokens.masked_fill(empty, 0)
    bytes_ = bytes_.masked_fill(empty, 0)
    rows = rows[:, None] if alias.shape[0] > 1 else torch.zeros_like(rows[:, None])
    endpoints = alias[rows, tokens, bytes_]
    return torch.where(empty, alias[rows, -1, 0] + 1, endpoints)


def _device_proposals(call, pending, fields, samples, width):
    """Keep canonical proposals for tensor consumers; pack only real slots for the host."""
    defaults, addresses, starts = [], [], []
    inactive = call.classes(1)
    for row, count in enumerate(call.counts):
        starts.append(len(defaults))
        defaults.extend([[(call.no_relation, 0), *([(inactive, 0)] * 4)] for _ in range(count)])
        addresses.extend((row, slot) for slot in range(count))
    copies, positions = [], []
    for f, (entries, (fixed, variable, values)) in enumerate(zip(pending, fields, strict=True)):
        for (row, slot, *_), point in zip(entries, fixed, strict=True):
            if point is not None:
                defaults[starts[row] + slot][f] = (point.token, point.byte)
        if values is not None:
            copies.append(values)
            positions.extend((starts[entries[i][0]] + entries[i][1], f) for i in variable)
    raw = torch.tensor(defaults, device=call.device)
    at = torch.tensor(positions, device=call.device).unbind(1)
    raw[at] = (torch.cat(copies) if len(copies) > 1 else copies[0]).to(raw.dtype)
    relation = raw[:, 0, 0]
    rows, slots = torch.tensor(addresses, device=call.device).unbind(1)
    endpoints = proposal_boundaries(call.canonical_alias, rows, relation, raw[:, 1:], call.no_relation)
    canonical = torch.cat((relation[:, None], endpoints), -1)
    device = canonical.new_full((call.documents, width, 5), -1)
    device[rows, slots] = canonical
    packed = torch.cat((canonical, raw[:, 1:].flatten(1)), -1).cpu().tolist()
    host = []
    for d, (start, count) in enumerate(zip(starts, call.counts, strict=True)):
        own = []
        for q, entry in enumerate(packed[start:start + count]):
            rel, coords = entry[0], entry[5:]
            if rel < 0 or any(value < 0 for value in coords):
                raise ValueError("a draw from an impossible event")
            samples[d].facts[q] = [rel, *coords[::2]]
            samples[d].endpoints[q] = [Point(token, byte) for token, byte in zip(coords[::2], coords[1::2], strict=True)]
            samples[d].count += rel != call.no_relation
            own.append(entry[:5])
        host.append(own + [[-1] * 5] * (width - count))
    return ProposalDraws(samples, host, device)


def _point_tensor(device, field):
    points, variable, drawn = field
    if len(variable) == len(points):
        return drawn
    coords = torch.tensor([(p.token, p.byte) if p is not None else (0, 0) for p in points], device=device)
    if variable:
        coords[torch.tensor(variable, device=device)] = drawn.long()
    return coords


def _keyed_end_inputs(call, entries, starts, field, path):
    """Keep fixed values out of the batched draw while preserving each uniform."""
    result, variable, specs = [], [], []
    for i, (_, _, _, raw, _) in enumerate(entries):
        spec = raw[2] if raw[0] == "key" else raw
        if spec[0] == "point":
            result.append(spec[1])
        elif spec[0] == "set" and len(spec[1]) == 1:
            result.append(spec[1][0])
        else:
            result.append(None)
            variable.append(i)
            specs.append(spec)
    if not variable:
        return result, variable, specs, None

    device = call.device
    d, q, state, uniform = _coordinates(call, [entries[i] for i in variable], field, path)
    start_points = _point_tensor(device, starts)
    if len(variable) != len(entries):
        start_points = start_points[torch.tensor(variable, device=device)]
    token, byte = start_points.unbind(1)
    key = call.canonical_alias[d, token.clamp_min(0), byte.clamp_min(0)].masked_fill((token < 0) | (byte < 0), -1)
    return result, variable, specs, (torch.stack((d, q, state, key), -1), uniform)


def _keyed_end_values(call, keyed, pending, fields, path):
    parts = [_keyed_end_inputs(call, pending[end], fields[end - 1], end, path) for end in (2, 4)]
    counts = [len(indices) for _, indices, _, _ in parts]
    batches = [batch for _, _, _, batch in parts if batch is not None]
    if not batches:
        return [(result, variable, None) for result, variable, _, _ in parts]
    coordinates, uniform = batches[0] if len(batches) == 1 else (torch.cat(x) for x in zip(*batches, strict=True))
    d, q, state, key = coordinates.unbind(1)
    specs = [spec for _, _, restrictions, _ in parts for spec in restrictions]
    device = call.device

    # Live alias and FP64 token-CDF scratch, plus the operator's token/byte rows.
    tokens, bytes_ = call.byte_source.shape[-2:]
    row_bytes = 8 * (4 * tokens * bytes_ + 2 * tokens)
    per_tile = max(1, call.program_workspace() // row_bytes)
    drawn = torch.empty((len(specs), 2), dtype=torch.long, device=device)
    for begin in range(0, len(specs), per_tile):
        stop = min(begin + per_tile, len(specs))
        at = slice(begin, stop)
        subjects = max(0, min(stop, counts[0]) - begin)
        rows = keyed.draw_rows(d[at], q[at], subjects, key[at], specs[at], state[at])
        token = categorical(torch.logsumexp(rows.double(), -1), uniform[at, 0]).long()
        byte = (categorical(rows[torch.arange(len(token), device=device), token.clamp_min(0)], uniform[at, 1])
                if bytes_ > 1 else torch.zeros_like(token))
        drawn[at, 0], drawn[at, 1] = token, byte
    return [(result, indices, values if len(indices) else None)
            for (result, indices, _, _), values in zip(parts, drawn.split(counts), strict=True)]


def _coordinates(call, chosen, field, path):
    """Document, slot, leaf state and value uniforms of each selected draw."""
    if path is None:
        d, q, state = torch.tensor([entry[:3] for entry in chosen], device=call.device).unbind(1)
        uniform = torch.tensor([entry[4] for entry in chosen], dtype=torch.float64, device=call.device)
        return d, q, state, uniform
    # The device traversal keeps each leaf state and slot-local uniform index for these gathers.
    latent, streams = path
    d, q, extra = torch.tensor([(entry[0], entry[1], entry[4]) for entry in chosen], device=call.device).unbind(1)
    at = 1 + 15 * q + 3 * field
    first = 1 + 24 * q + latent[d, at + 2]
    return d, q, latent[d, at + 1].long(), torch.stack((streams[d, first], streams[d, first + extra]), -1)


def _field_values(call, bank, event, field, entries, path):
    result, variable = [], []
    for i, (_, _, _, spec, _) in enumerate(entries):
        if spec[0] == "point":
            result.append(spec[1])
        elif spec[0] == "token":
            result.append(Point(spec[1], 0))
        elif spec[0] == "aliases" and not spec[2] and len(spec[1]) == 1:
            result.append(spec[1][0])
        else:
            variable.append(i)
            result.append(None)
    if not variable:
        return result, variable, None
    chosen = [entries[i] for i in variable]
    d, q, state, uniform = _coordinates(call, chosen, field, path)
    table_d = d if bank.table.shape[0] > 1 else torch.zeros_like(d)
    scores = event[d, q] + bank.table[table_d, :, state]
    excluded, aliases, points = [], [], []
    for row, (_, _, _, spec, _) in enumerate(chosen):
        if spec[0] == "tokens":
            excluded.extend((row, token) for token in spec[1])
        else:
            alias_row = len(aliases)
            aliases.append((row, spec[2]))
            points.extend((alias_row, p.token, p.byte) for p in spec[1])
    if excluded:
        at = torch.tensor(excluded, device=call.device).T
        scores[at[0], at[1]] = NEG_INF
    alias_law = alias_rows = None
    if aliases:
        alias_index = torch.tensor(aliases, dtype=torch.long, device=call.device)
        alias_rows = alias_index[:, 0]
        law = bank.byte_law.dense()[d[alias_rows], q[alias_rows]].double()
        allowed = alias_index[:, 1].bool().reshape(-1, 1, 1).expand_as(law).clone()
        if points:
            at = torch.tensor(points, device=call.device).T
            allowed[at[0], at[1], at[2]] = ~alias_index[at[0], 1].bool()
        alias_law = law.masked_fill(~allowed, NEG_INF)
        scores = scores.double()
        scores[alias_rows] += torch.logsumexp(alias_law, -1)
    tokens = categorical(scores, uniform[:, 0])
    if field == RELATION or call.byte_source.shape[2] <= 1:
        bytes_ = torch.zeros_like(tokens)
    else:
        # An impossible token row will be rejected after the single output copy.
        safe = tokens.clamp_min(0)
        law = bank.byte_law.rows(d, q, safe)
        if aliases:
            law = law.double()
            law[alias_rows] = alias_law[torch.arange(len(aliases), device=call.device), safe[alias_rows]]
        bytes_ = categorical(law, uniform[:, 1])
    return result, variable, torch.stack((tokens, bytes_), -1)
