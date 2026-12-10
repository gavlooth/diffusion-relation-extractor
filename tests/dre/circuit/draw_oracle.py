"""Exact draws from the circuit's law (forward filtering, backward sampling) with the uniform
numbers consumed in the Rust order, so a draw from recorded uniforms is the Rust draw
(`ChainCall::sample`, `rust/crates/dre-relations/src/chain_queries.rs:1166`).

Per document the stream holds `1 + 24 · slots` uniforms: the last root first, then per slot from the
last, at `1 + 24 · slot`: EMPTY or positive, the program row, per role (object first) the role
entry, the start state, the two fields' value uniforms, the end state, then the relation's uniforms,
and the previous root.
"""

import math
from dataclasses import dataclass

import torch

from dre.circuit.evidence import RELATION, Point, Points
from dre.circuit.log_space import NEG_INF, finite


def per_document(slots: int) -> int:
    """Uniforms one document's draw consumes at most (`ChainUniforms::per_document`)."""
    return 1 + 24 * slots


@dataclass
class DocumentSample:
    """One fact per slot in chain coordinates: `facts[q] = [relation, token × 4]` (inactive = V) and
    the four exact endpoints; `count` positive slots."""

    count: int
    facts: list[list[int]]
    endpoints: list[list[Point]]


def sum_log_weights(weights) -> float:
    weights = list(weights)
    shift = max(weights, default=NEG_INF)
    if shift == NEG_INF:
        return shift
    return shift + math.log(sum(math.exp(w - shift) for w in weights))


def categorical(log_weights, uniform: float) -> int:
    """Inverse CDF of unnormalised log weights; the last positive class absorbs roundoff."""
    weights = list(log_weights)
    total = sum_log_weights(weights)
    if not math.isfinite(total):
        raise ValueError("a draw from an impossible event")
    cumulative, last = 0.0, 0
    for index, weight in enumerate(weights):
        if weight == NEG_INF:
            continue
        last = index
        cumulative += math.exp(weight - total)
        if uniform < cumulative:
            return index
    return last


class _Stream:
    def __init__(self, uniforms, cursor):
        self.uniforms, self.cursor = uniforms, cursor

    def __call__(self) -> float:
        value = self.uniforms[self.cursor]
        self.cursor += 1
        return value


def _host(tensor: torch.Tensor) -> list:
    return tensor.detach().to(torch.float64).cpu().tolist()


@torch.no_grad()
def sample(pass_, uniforms: list[list[float]]) -> list[DocumentSample]:
    """One exact draw of every document from the pass's law (its evidence is its condition)."""
    call = pass_.call
    documents, slots, states = call.documents, call.slots, call.states
    if len(uniforms) != documents:
        raise ValueError("one uniform stream per document")
    inactive = call.classes(1)
    banks = pass_.conditioned.banks
    out = torch.stack(pass_.forward.out, 1) if slots else None
    positive = pass_.entry + pass_.inputs.positive
    empty = pass_.entry + pass_.inputs.empty
    gates = call.edge_gates()
    weights = pass_.transfer.weights
    groups, width = call.groups, states // call.groups
    group_of = torch.arange(states, device=call.device) // width
    tails = [tail.reshape(documents, slots, states) for tail in pass_.inputs.arms["tails"]]
    plain_ends = [pass_.inputs.leaves[2], pass_.inputs.leaves[4]]
    events = [call.leaf_event(banks[f], pass_.evidence, f, call.padded())[0] for f in range(len(banks))]

    def edge_row(d, q, edge, origin) -> list:
        """log K_edge(origin, ·) of slot q of document d."""
        normaliser = pass_.normalisers[d, q, edge, origin]
        if torch.isinf(normaliser):
            return [NEG_INF] * states
        row = weights[edge, origin] + gates[d, q, edge, group_of[origin]][group_of] - normaliser
        return _host(row)

    def edge_column(d, q, edge, target) -> list:
        """log K_edge(·, target) of slot q of document d."""
        normaliser = pass_.normalisers[d, q, edge]
        column = weights[edge, :, target] + gates[d, q, edge][group_of, group_of[target]] - finite(normaliser)
        return _host(column.masked_fill(torch.isinf(normaliser), NEG_INF))

    samples, pending = [], []
    for d in range(documents):
        count = call.counts[d]
        u = uniforms[d]
        if len(u) < per_document(count):
            raise ValueError("too few uniforms for the document")
        facts = [[call.no_relation] + [inactive] * 4 for _ in range(count)]
        endpoints = [[Point(inactive, 0)] * 4 for _ in range(count)]
        if count:
            root = categorical(_host(out[d, count - 1]), u[0])
            for q in reversed(range(count)):
                draw = _Stream(u, 1 + 24 * q)
                is_empty = categorical([float(positive[d, q, root]), float(empty[d, q, root])], draw()) == 1
                if not is_empty:
                    row_uniform = draw()
                    program = pass_.inputs.programs[q]
                    selected = None
                    if program is not None and d not in program.plain_documents:
                        parts = pass_.inputs.arms["programs"].of(q)
                        rows = _host(parts["relation"][:, root] + parts["roles"][0][:, root] + parts["roles"][1][:, root])
                        rows = [w if program.row_documents[r] == d else NEG_INF for r, w in enumerate(rows)]
                        selected = (program, parts, categorical(rows, row_uniform))
                    for role in (1, 0):
                        first, second = 2 * role + 1, 2 * role + 2
                        root_edge = edge_row(d, q, first, root)
                        entry_uniform = draw()
                        if selected is not None:
                            program, parts, row = selected
                            entries = [i for i, entry in enumerate(program.entries[role + 1]) if entry[0] == row]
                            tail_rows = parts["tails"][role]
                            pick = entries[categorical(
                                [sum_log_weights(a + b for a, b in zip(root_edge, _host(tail_rows[i]))) for i in entries],
                                entry_uniform)]
                            specs = [_spec(program.entries[role + 1][pick][1]), _spec(program.entries[role + 1][pick][2])]
                            tail, end = _host(tail_rows[pick]), _host(parts["ends"][role][pick])
                        else:
                            fields = pass_.evidence[d].fields[q]
                            specs = [_plain_spec(fields[first]), _plain_spec(fields[second])]
                            tail, end = _host(tails[role][d, q]), _host(plain_ends[role][d, q])
                        start = categorical([a + b for a, b in zip(root_edge, tail)], draw())
                        field_uniforms = [_uniforms(spec, field, draw) for spec, field in zip(specs, (first, second))]
                        stop = categorical([a + b for a, b in zip(end, edge_row(d, q, second, start))], draw())
                        for field, state, spec, field_uniform in zip((first, second), (start, stop), specs, field_uniforms):
                            pending.append((d, q, field, state, spec, field_uniform))
                    relation_uniform = draw()
                    if selected is not None:
                        program, parts, row = selected
                        leaves = _host(parts["relation_leaves"][:, root])
                        entry = categorical([w if program.entries[0][i][0] == row else NEG_INF for i, w in enumerate(leaves)],
                                            relation_uniform)
                        spec = _spec(program.entries[0][entry][1])
                    else:
                        spec = _plain_spec(pass_.evidence[d].fields[q][RELATION])
                    pending.append((d, q, RELATION, root, spec, _uniforms(spec, RELATION, draw)))
                if q > 0:
                    root = categorical([a + b for a, b in zip(_host(out[d, q - 1]), edge_column(d, q, 0, root))], draw())
        samples.append(DocumentSample(0, facts, endpoints))
    for d, q, field, state, spec, field_uniform in pending:
        point = _draw_value(pass_, banks[field], events[field], field, d, q, state, spec, field_uniform)
        if field == RELATION:
            samples[d].facts[q][RELATION] = point.token
        else:
            samples[d].facts[q][field] = point.token
            samples[d].endpoints[q][field - 1] = point
    for sample_ in samples:
        sample_.count = sum(fact[RELATION] != call.no_relation for fact in sample_.facts)
    return samples


def _plain_spec(value):
    """`DrawSpec::plain`: exact points draw among their aliases; anything else draws a token."""
    if isinstance(value, Points):
        return ("aliases", tuple(sorted(set(value.points))), False)
    return ("tokens", ())


def _spec(leaf):
    """`DrawSpec::leaf` of a program leaf."""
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


def _uniforms(spec, field, draw):
    if spec[0] in ("point", "token"):
        return (0.0, 0.0)
    first = draw()
    return (first, 0.0 if field == RELATION else draw())


def _draw_value(pass_, bank, event, field, d, q, state, spec, uniforms) -> Point:
    call = pass_.call
    kind = spec[0]
    if kind == "point":
        return spec[1]
    if kind == "token":
        return Point(spec[1], 0)
    table = bank.table[d if bank.table.shape[0] > 1 else 0, :, state]
    scores = event[d, q] + table
    if kind == "aliases" and not spec[2] and len(spec[1]) == 1:
        return spec[1][0]
    if kind == "tokens":
        scores = _host(scores)
        token = categorical([NEG_INF if t in spec[1] else s for t, s in enumerate(scores)], uniforms[0])
        if field == RELATION or call.byte_source.shape[2] <= 1:
            return Point(token, 0)
        at = lambda value: torch.tensor([value], device=call.device)  # noqa: E731
        law = _host(bank.byte_law.rows(at(d), at(q), at(token))[0])
        return Point(token, categorical(law, uniforms[1]))
    points, excluded = spec[1], spec[2]
    classes = call.classes(field)
    law = bank.byte_law.dense()[d, q]
    if excluded:
        law = law.clone()
        for point in points:
            law[point.token, point.byte] = NEG_INF
        allowed = _host(law)
        scores = _host(scores)
        token = categorical([scores[t] + sum_log_weights(allowed[t]) for t in range(classes)], uniforms[0])
        return Point(token, categorical(allowed[token], uniforms[1]))
    law = _host(law)
    scores = _host(scores)
    groups = []
    for point in points:
        if groups and groups[-1][0].token == point.token:
            groups[-1].append(point)
        else:
            groups.append([point])
    group = categorical([scores[g[0].token] + sum_log_weights(law[p.token][p.byte] for p in g) for g in groups],
                        uniforms[0])
    chosen = groups[group]
    return chosen[categorical([law[p.token][p.byte] for p in chosen], uniforms[1])]


from dre.circuit import programs as program_rows
from dre.circuit.call import Bank
from dre.circuit.evidence import ChainEvidence, Hidden, Values
from dre.circuit.log_space import scatter_log_sum


def field_masks(self, evidence: list[ChainEvidence], field: int) -> tuple[torch.Tensor, torch.Tensor]:
        """`revealed [D, Q]` and `allowed [D, Q, V]` of one field (`ChainCall::field_masks`)."""
        documents, slots, classes = self.documents, self.slots, self.classes(field)
        revealed = torch.zeros(documents, slots, dtype=torch.bool)
        allowed = torch.zeros(documents, slots, classes, dtype=torch.bool)
        for d, document in enumerate(evidence):
            for q, fields in enumerate(document.fields):
                value = fields[field]
                if isinstance(value, Values):
                    revealed[d, q] = True
                    for v in value.values:
                        if v > classes - (1 if field == RELATION else 0):
                            raise ValueError("field value outside its support")
                        if v < classes:
                            allowed[d, q, v] = True
                elif isinstance(value, Points):
                    if field == RELATION:
                        raise ValueError("relation evidence uses relation class values")
                    revealed[d, q] = True
                    for point in value.points:
                        allowed[d, q, point.token] = True
        return revealed.to(self.device), allowed.to(self.device)


def leaf_event(self, bank: Bank, evidence, field: int, padded: torch.Tensor):
        """The event's value weights (log ψ, −∞ outside a revealed set, plus soft evidence) and the
        slots whose leaf is one (`ChainCall::leaf_event`, `chain_circuit.rs:1508`)."""
        revealed, allowed = self.field_masks(evidence, field)
        event = bank.potential.masked_fill(revealed.unsqueeze(-1) & ~allowed, NEG_INF)
        if field == RELATION:
            event = event.clone()
            event[:, :, self.no_relation] = NEG_INF
        if bank.soft is not None:
            return event + bank.soft, padded
        return event, (padded if field == RELATION else (~revealed) | padded)


def _with_point_leaves(self, leaf, bank: Bank, evidence, field: int):
        """Exact leaves of plain slots revealed as exact (token, byte) points (`with_alias_leaves`)."""
        if field == RELATION:
            return leaf
        entries = [(d, q, value.points) for d, document in enumerate(evidence)
                   for q, fields in enumerate(document.fields)
                   if isinstance(value := fields[field], Points) and not program_rows.program_document(document, q)]
        if not entries:
            return leaf
        rows = point_set_leaves(bank, entries)
        cells = torch.tensor([d * self.slots + q for d, q, _ in entries], device=self.device)
        return leaf.reshape(-1, self.states).index_copy(0, cells, rows).reshape(leaf.shape)


def point_rows(bank: Bank, d, q, points) -> torch.Tensor:
    """Leaf rows `[P, S]` of single exact points: ψ(t) + soft(t) + log p(b|t) + log π(t, ·) − log n
    (`endpoint_value_rows`, `chain_kernels.rs:581`)."""
    t = torch.tensor([p.token for p in points], device=bank.potential.device)
    b = torch.tensor([p.byte for p in points], device=bank.potential.device)
    score = bank.score()[d, q, t]
    law = bank.byte_law.rows(d, q, t).gather(1, b.unsqueeze(1)).squeeze(1)
    table = bank.table[d if bank.table.shape[0] > 1 else torch.zeros_like(d), t]
    return (score + law).unsqueeze(1) + table - finite(bank.normaliser[d, q])


def point_set_leaves(bank: Bank, entries) -> torch.Tensor:
    """Leaves `[E, S]` of exact point sets: each set's points summed in log space
    (`sparse_endpoint_leaves`, `chain_partial.rs:60`). An empty set has no mass."""
    device = bank.potential.device
    owners, d, q, points = [], [], [], []
    for entry, (document, slot, entry_points) in enumerate(entries):
        for point in entry_points:
            owners.append(entry)
            d.append(document)
            q.append(slot)
            points.append(point)
    states = bank.normaliser.shape[-1]
    if not points:
        return torch.full((len(entries), states), NEG_INF, dtype=bank.normaliser.dtype, device=device)
    rows = point_rows(bank, torch.tensor(d, device=device), torch.tensor(q, device=device), points)
    return scatter_log_sum(rows, torch.tensor(owners, device=device), len(entries))
