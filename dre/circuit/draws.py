"""Exact circuit draws, with the recorded stream order preserved.

Each document uses the last root's uniform first, then the stream at ``1 + 24*q``
for slot q, backwards. Branches consume the same uniforms as the scalar draw;
only independent documents and field values are evaluated together.
"""

from dataclasses import dataclass

import torch

from dre.circuit.evidence import RELATION, Point, Points
from dre.circuit.log_space import NEG_INF, finite


def per_document(slots: int) -> int:
    return 1 + 24 * slots


@dataclass
class DocumentSample:
    count: int
    facts: list[list[int]]
    endpoints: list[list[Point]]


def categorical(weights, uniforms):
    """Independent inverse CDFs in float64, including the scalar roundoff rule.

    Impossible rows return zero and a false validity bit: callers only reject rows
    actually visited, not impossible alternatives of another branch.
    """
    weights = weights.double()
    total = torch.logsumexp(weights, -1)
    valid = torch.isfinite(total)
    cumulative = (weights - finite(total).unsqueeze(-1)).exp().cumsum(-1)
    hit = uniforms.unsqueeze(-1) < cumulative
    first = hit.to(torch.int8).argmax(-1)
    last = weights.shape[-1] - 1 - torch.isfinite(weights).flip(-1).to(torch.int8).argmax(-1)
    return torch.where(hit.any(-1), first, last), valid


def _plain_spec(value):
    if isinstance(value, Points):
        return ("aliases", tuple(sorted(set(value.points))), False)
    return ("tokens", ())


def _spec(leaf):
    kind = leaf[0]
    if kind == "value":
        return ("token", leaf[1])
    if kind == "point":
        return ("point", leaf[1])
    if kind == "plain":
        return ("tokens", ())
    if kind == "except":
        return ("tokens", tuple(leaf[1]))
    return ("aliases", tuple(sorted(set(leaf[1]))), kind == "except_points")


@torch.no_grad()
def sample(pass_, uniforms: list[list[float]]) -> list[DocumentSample]:
    """Draw on the device; copy the selected paths, then the field values, once."""
    call = pass_.call
    documents, slots, states = call.documents, call.slots, call.states
    if len(uniforms) != documents:
        raise ValueError("one uniform stream per document")
    if any(len(u) < per_document(count) for u, count in zip(uniforms, call.counts)):
        raise ValueError("too few uniforms for the document")
    inactive = call.classes(1)
    samples = [DocumentSample(0, [[call.no_relation] + [inactive] * 4 for _ in range(count)],
                              [[Point(inactive, 0)] * 4 for _ in range(count)]) for count in call.counts]
    if not slots or not documents:
        return samples
    banks = pass_.conditioned.banks
    events = pass_.inputs.events
    device = call.device
    u = torch.tensor([list(row[:per_document(slots)]) + [0.] * max(0, per_document(slots) - len(row))
                      for row in uniforms], dtype=torch.float64, device=device)
    # All ragged program indices and spec sizes cross to the device together.
    metadata, specs, plans = [], [], []

    def pack(values, columns=1):
        start = len(metadata)
        metadata.extend(values)
        return (start, len(metadata), columns)

    def spec_id(spec, field):
        index = len(specs)
        specs.append(spec)
        metadata.append(0 if spec[0] in ("point", "token") else (1 if field == RELATION else 2))
        return index, len(metadata) - 1

    for q, program in enumerate(pass_.inputs.programs):
        plain = []
        for d in range(documents):
            fields = pass_.evidence[d].fields[q] if q < call.counts[d] else [None] * 5
            plain.append([spec_id(_plain_spec(value), f) for f, value in enumerate(fields)])
        row_documents = ([] if program is None else program.row_documents) + list(range(documents))
        rows = len(row_documents) - documents
        segments = []
        for segment, fields in enumerate(((0,), (1, 2), (3, 4))):
            entries = [] if program is None else program.entries[segment]
            owners = [entry[0] for entry in entries] + list(range(rows, rows + documents))
            ids, counts = [], []
            for entry in entries:
                for side, field in enumerate(fields, 1):
                    index, size = spec_id(_spec(entry[side]), field)
                    ids.append(index)
                    counts.append(size)
            for d in range(documents):
                for field in fields:
                    index, size = plain[d][field]
                    ids.append(index)
                    counts.append(size)
            segments.append((pack(owners), pack(ids, len(fields)), pack(counts, len(fields))))
        use_program = [int(program is not None and d in program.documents) for d in range(documents)]
        plans.append((pack(row_documents), pack(use_program), pack([1] * rows + [0] * documents), segments))
    indices = torch.tensor(metadata, dtype=torch.long, device=device)

    def unpack(part):
        start, end, columns = part
        return indices[start:end].reshape(-1, columns).squeeze(-1) if columns == 1 else indices[start:end].reshape(-1, columns)

    d = torch.arange(documents, device=device)
    counts = torch.tensor(call.counts, device=device)
    group_of = torch.arange(states, device=device) // (states // call.groups)
    gates, weights = call.edge_gates(), pass_.transfer.weights
    out = torch.stack(pass_.forward.out, 1)
    positive, empty = pass_.entry + pass_.inputs.positive, pass_.entry + pass_.inputs.empty
    tails = [tail.reshape(documents, slots, states) for tail in pass_.inputs.arms["tails"]]
    invalid = torch.zeros(documents, dtype=torch.bool, device=device)

    def choose(log_weights, uniform, visited):
        nonlocal invalid
        picked, valid = categorical(log_weights, uniform)
        invalid |= visited & ~valid
        return picked

    root = choose(out[d, (counts - 1).clamp_min(0)], u[:, 0], counts > 0)
    paths, positives = [], []
    for q in reversed(range(slots)):
        active = counts > q
        cursor = torch.full_like(d, 1 + 24 * q)

        def draw(advance=1):
            nonlocal cursor
            at = cursor
            cursor = cursor + advance
            return at

        def edge_row(edge, origin):
            norm = pass_.normalisers[d, q, edge, origin]
            row = weights[edge, origin] + gates[d, q, edge, group_of[origin]][:, group_of] - finite(norm).unsqueeze(-1)
            return row.masked_fill(torch.isinf(norm).unsqueeze(-1), NEG_INF)

        is_positive = active & (choose(torch.stack((positive[d, q, root], empty[d, q, root]), -1),
                                      u[d, draw()], active) == 0)
        positives.append(is_positive)
        empty_next = cursor
        row_at = draw(is_positive.long())
        row_part, program_part, row_kind_part, segments = plans[q]
        row_documents = unpack(row_part)
        program = pass_.inputs.programs[q]
        parts = None if program is None else pass_.inputs.arms["programs"].of(q)
        if parts is None:
            row = d
        else:
            masses = parts["relation"][:, root] + parts["roles"][0][:, root] + parts["roles"][1][:, root]
            row_weights = torch.cat((masses, masses.new_zeros(documents, documents))).T
            use_program = unpack(program_part).bool()
            allowed = (row_documents.unsqueeze(0) == d.unsqueeze(1)) & (use_program.unsqueeze(1) == unpack(row_kind_part).bool())
            row = choose(row_weights.masked_fill(~allowed, NEG_INF), u[d, row_at], is_positive)
        path = [None] * 5
        for role in (1, 0):
            first, second = 2 * role + 1, 2 * role + 2
            owner_part, spec_part, size_part = segments[role + 1]
            owners, ids = unpack(owner_part), unpack(spec_part)
            sizes = indices[unpack(size_part)]
            entry_documents = row_documents[owners]
            tail, end = tails[role][:, q], pass_.inputs.leaves[second][:, q]
            if parts is not None:
                tail = torch.cat((parts["tails"][role], tail))
                end = torch.cat((parts["ends"][role], end))
            edge = edge_row(first, root)
            entry_mass = torch.logsumexp(edge[entry_documents].double() + tail.double(), -1)
            entry_weights = entry_mass.unsqueeze(0).expand(documents, -1).masked_fill(owners.unsqueeze(0) != row.unsqueeze(1), NEG_INF)
            pick = choose(entry_weights, u[d, draw()], is_positive)
            start = choose(edge.double() + tail[pick].double(), u[d, draw()], is_positive)
            value_at = []
            for side in range(2):
                size = sizes[pick, side]
                at = draw(size)
                value_at.append((at, at + (size == 2).long()))
            stop = choose(end[pick].double() + edge_row(second, start).double(), u[d, draw()], is_positive)
            for side, (field, state) in enumerate(((first, start), (second, stop))):
                path[field] = torch.stack((ids[pick, side], state, *value_at[side]), -1)
        owner_part, spec_part, size_part = segments[0]
        owners, ids = unpack(owner_part), unpack(spec_part)
        relation_at = draw()
        if parts is None:
            pick = d
        else:
            leaves = torch.cat((parts["relation_leaves"][:, root], pass_.inputs.leaves[0][:, q, root]))
            relation_weights = leaves.T.masked_fill(owners.unsqueeze(0) != row.unsqueeze(1), NEG_INF)
            pick = choose(relation_weights, u[d, relation_at], is_positive)
        size = indices[unpack(size_part)][pick]
        at = draw(size)
        path[0] = torch.stack((ids[pick], root, at, at), -1)
        paths.append(torch.stack(path, 1))
        if q:
            norm = pass_.normalisers[:, q, 0]
            column = weights[0, :, root].T + gates[d[:, None], q, 0, group_of[None, :], group_of[root, None]] - finite(norm)
            column = column.masked_fill(torch.isinf(norm), NEG_INF)
            previous = choose(out[:, q - 1].double() + column.double(),
                              u[d, torch.where(is_positive, cursor, empty_next)], active)
            root = torch.where(active, previous, root)
    if invalid.any():
        raise ValueError("a draw from an impossible event")
    paths = torch.stack(paths, 1).flip(1).cpu().tolist()
    positives = torch.stack(positives, 1).flip(1).cpu().tolist()
    pending = [[] for _ in banks]
    for d, document in enumerate(paths):
        for q in range(call.counts[d]):
            if positives[d][q]:
                for f, (spec, state, first, second) in enumerate(document[q]):
                    pending[f].append((d, q, state, specs[spec], (uniforms[d][first], uniforms[d][second])))
    for field, entries in enumerate(pending):
        for (d, q, _, _, _), point in zip(entries, _draw_values(call, banks[field], events[field], field, entries)):
            samples[d].facts[q][field] = point.token
            if field:
                samples[d].endpoints[q][field - 1] = point
    for drawn in samples:
        drawn.count = sum(fact[0] != call.no_relation for fact in drawn.facts)
    return samples


def _draw_values(call, bank, event, field, entries):
    """Batch token and alias draws of one field, constructing sparse indices once."""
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
        return result
    chosen = [entries[i] for i in variable]
    index = torch.tensor([[d, q, state] for d, q, state, _, _ in chosen], device=call.device)
    d, q, state = index.unbind(1)
    uniform = torch.tensor([u for _, _, _, _, u in chosen], dtype=torch.float64, device=call.device)
    table_d = d if bank.table.shape[0] > 1 else torch.zeros_like(d)
    scores = (event[d, q] + bank.table[table_d, :, state]).double()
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
        scores[alias_rows] += torch.logsumexp(alias_law, -1)
    tokens, valid = categorical(scores, uniform[:, 0])
    if field == RELATION or call.byte_source.shape[2] <= 1:
        bytes_ = torch.zeros_like(tokens)
    else:
        law = bank.byte_law.rows(d, q, tokens).double()
        if aliases:
            law[alias_rows] = alias_law[torch.arange(len(aliases), device=call.device), tokens[alias_rows]]
        bytes_, byte_valid = categorical(law, uniform[:, 1])
        valid &= byte_valid
    if not valid.all():
        raise ValueError("a draw from an impossible event")
    for i, (token, byte) in zip(variable, torch.stack((tokens, bytes_), -1).cpu().tolist()):
        result[i] = Point(token, byte)
    return result
