"""Slot programs: a positive slot as a sum of rows when the plain product of leaves cannot hold
its event (`rust/crates/dre-relations/src/chain_partial.rs`).

Known-false tuple sets (training's checked negatives) are excluded by partitioning the remaining
positive facts into disjoint rows (plan §A1.7): relations in no set; per group of relations with
equal exclusions, subject pairs in no set; per group of subject pairs with equal excluded object
pairs, object pairs outside those. Supplied mentions and per-slot pair lists constrain whole
(start, end) pairs: one entry per allowed pair. No mass is formed as a difference.

A row's positive mass at root `z` is (Σ relation entries)(Σ subject entries)(Σ object entries); an
entry of a role is `B_e1(L_start + B_e2(L_end))` (edges 1, 2 subject; 3, 4 object). A document's
positive emission at the slot is the sum of its rows.

Leaf specifications: `("plain",)` the field's own leaf; `("value", v)`; `("except", values)` the
evidence's values outside `values`; `("point", p)`; `("set", points)`; `("except_points", points)`
every legal (token, byte) of the evidence outside `points`.
"""

from dataclasses import dataclass, field

import torch

from dre.circuit.evidence import RELATION, ChainEvidence, Hidden, Point, Points, Values
from dre.circuit.log_space import NEG_INF, finite, log_product, log_sum, scatter_log_sum

PLAIN = ("plain",)


@dataclass
class SlotProgram:
    slot: int
    #: documents whose positive branch at this slot is the program's rows
    documents: list[int] = field(default_factory=list)
    #: documents at this slot whose positive branch uses the ordinary leaves
    plain_documents: list[int] = field(default_factory=list)
    row_documents: list[int] = field(default_factory=list)
    #: per segment (relation, subject, object): (row, start leaf, end leaf); relation entries repeat the leaf
    entries: list[list[tuple]] = field(default_factory=lambda: [[], [], []])


def allowed(evidence: ChainEvidence, slot: int, field_index: int, value: int) -> bool:
    value_evidence = evidence.fields[slot][field_index]
    if isinstance(value_evidence, Values):
        return value in value_evidence.values
    if isinstance(value_evidence, Points):
        return any(point.token == value for point in value_evidence.points)
    return True


def endpoint_matches(value_evidence, point: Point) -> bool:
    if isinstance(value_evidence, Values):
        return point.token in value_evidence.values
    if isinstance(value_evidence, Points):
        return point in value_evidence.points
    return True


def program_document(evidence: ChainEvidence, slot: int) -> bool:
    """Whether one document needs a pair or exclusion program at this slot (`program_document`)."""
    return (evidence.supplied_endpoint_mentions is not None or bool(evidence.absent_at(slot))
            or any(evidence.endpoint_pairs(slot, role) is not None for role in range(2)))


def exclusion_groups(sets):
    """Every excluded relation, and the groups of relations whose (subject pair → object pairs)
    maps are equal, in the order of the Rust `BTreeMap`s (`exclusion_groups`)."""
    excluded: dict[int, dict] = {}
    for tuple_set in sets:
        for relation in tuple_set.relations:
            subjects = excluded.setdefault(relation, {})
            for subject in tuple_set.subjects:
                subjects.setdefault(subject, set()).update(tuple_set.objects)
    relations = sorted(excluded)
    groups: dict[tuple, list[int]] = {}
    for relation in relations:
        key = tuple(sorted((subject, tuple(sorted(objects))) for subject, objects in excluded[relation].items()))
        groups.setdefault(key, []).append(relation)
    return relations, [(groups[key], {s: set(o) for s, o in key}) for key in sorted(groups)]


def by_objects(subjects: dict) -> list[tuple[set, list]]:
    """One map's subject pairs grouped by their equal excluded object pairs (`by_objects`)."""
    groups: dict[tuple, list] = {}
    for subject in sorted(subjects):
        groups.setdefault(tuple(sorted(subjects[subject])), []).append(subject)
    return [(set(objects), groups[objects]) for objects in sorted(groups)]


class _Rows:
    """Builder of one slot's rows and entries (`Rows`, `chain_partial.rs:412`)."""

    def __init__(self, call, slot: int):
        self.call, self.slot = call, slot
        self.program = SlotProgram(slot)

    def row(self, document: int) -> int:
        self.program.row_documents.append(document)
        return len(self.program.row_documents) - 1

    def entry(self, segment: int, row: int, start, end) -> None:
        self.program.entries[segment].append((row, start, end))

    def positive(self, row: int, document: int, evidence: ChainEvidence) -> None:
        self.entry(0, row, PLAIN, PLAIN)
        self.pairs_outside(1, row, document, evidence, set())
        self.pairs_outside(2, row, document, evidence, set())

    def except_values(self, evidence: ChainEvidence, field_index: int, excluded) -> tuple:
        mask = set(excluded)
        if field_index == RELATION:
            mask.add(self.call.no_relation)
        value_evidence = evidence.fields[self.slot][field_index]
        if isinstance(value_evidence, Values):
            mask.update(v for v in range(self.call.classes(field_index)) if v not in value_evidence.values)
        return ("except", tuple(sorted(mask)))

    def endpoint_outside(self, evidence: ChainEvidence, field_index: int, excluded: set) -> tuple:
        value_evidence = evidence.fields[self.slot][field_index]
        if isinstance(value_evidence, Points):
            return ("set", tuple(sorted({p for p in value_evidence.points if p not in excluded})))
        if not excluded:
            return PLAIN
        if isinstance(value_evidence, Hidden):
            return ("except_points", tuple(sorted(excluded)))
        tokens, bytes_ = self.call.classes(field_index), self.call.byte_source.shape[2]
        # The inactive class belongs only to the EMPTY branch; it has no byte aliases.
        points = {Point(t, b) for t in value_evidence.values if t < tokens for b in range(bytes_)}
        return ("set", tuple(sorted(points - excluded)))

    def allowed_pair_endpoints(self, segment: int, evidence: ChainEvidence, pair) -> bool:
        fields = (2 * segment - 1, 2 * segment)
        tokens, bytes_ = self.call.classes(1), self.call.byte_source.shape[2]
        return all(point.token < tokens and point.byte < bytes_
                   and endpoint_matches(evidence.fields[self.slot][f], point) for f, point in zip(fields, pair))

    def allowed_pair(self, segment: int, evidence: ChainEvidence, pair) -> bool:
        pairs = evidence.endpoint_pairs(self.slot, segment - 1)
        supplied = evidence.supplied_endpoint_mentions
        return ((pairs is None or pair in pairs) and (supplied is None or pair in supplied)
                and self.allowed_pair_endpoints(segment, evidence, pair))

    def pairs_outside(self, segment: int, row: int, document: int, evidence: ChainEvidence, excluded: set) -> None:
        """The (start, end) pairs of `segment` the evidence allows outside `excluded` (`pairs_outside`)."""
        fields = (2 * segment - 1, 2 * segment)
        role_pairs = evidence.endpoint_pairs(self.slot, segment - 1)
        supplied = evidence.supplied_endpoint_mentions
        mentions = role_pairs if role_pairs is not None else supplied
        if mentions is not None:
            shared = set(role_pairs) if role_pairs is not None and supplied is not None else None
            for pair in sorted(set(mentions)):
                if pair not in excluded and (shared is None or pair in shared) \
                        and self.allowed_pair_endpoints(segment, evidence, pair):
                    self.entry(segment, row, ("point", pair[0]), ("point", pair[1]))
            return
        if not excluded:
            self.entry(segment, row, self.endpoint_outside(evidence, fields[0], set()),
                       self.endpoint_outside(evidence, fields[1], set()))
            return
        starts = sorted({pair[0] for pair in excluded})
        self.entry(segment, row, self.endpoint_outside(evidence, fields[0], set(starts)),
                   self.endpoint_outside(evidence, fields[1], set()))
        for start in starts:
            if not endpoint_matches(evidence.fields[self.slot][fields[0]], start):
                continue
            objects = {pair[1] for pair in excluded if pair[0] == start}
            self.entry(segment, row, ("point", start), self.endpoint_outside(evidence, fields[1], objects))

    def avoiding(self, document: int, evidence: ChainEvidence) -> None:
        """The slot outside the union of the document's known-false sets (`avoiding`)."""
        excluded, groups = exclusion_groups(evidence.absent_at(self.slot))
        row = self.row(document)
        relations = self.except_values(evidence, RELATION, excluded)
        self.entry(0, row, relations, relations)
        self.pairs_outside(1, row, document, evidence, set())
        self.pairs_outside(2, row, document, evidence, set())
        for relations, subjects in groups:
            relations = [r for r in relations if allowed(evidence, self.slot, RELATION, r)]
            if not relations:
                continue
            row = self.row(document)
            for relation in relations:
                self.entry(0, row, ("value", relation), ("value", relation))
            self.pairs_outside(1, row, document, evidence, set(subjects))
            self.pairs_outside(2, row, document, evidence, set())
            subjects = {s: o for s, o in subjects.items() if self.allowed_pair(1, evidence, s)}
            for objects, pairs in by_objects(subjects):
                row = self.row(document)
                for relation in relations:
                    self.entry(0, row, ("value", relation), ("value", relation))
                for start, end in pairs:
                    self.entry(1, row, ("point", start), ("point", end))
                self.pairs_outside(2, row, document, evidence, objects)


def slot_programs(call, evidence: list[ChainEvidence]) -> list[SlotProgram | None]:
    """The program of every slot where some document needs one (`slot_programs`)."""
    programs = []
    for slot in range(call.slots):
        if not any(slot < call.counts[d] and program_document(evidence[d], slot) for d in range(call.documents)):
            programs.append(None)
            continue
        rows = _Rows(call, slot)
        for document, document_evidence in enumerate(evidence):
            if slot >= call.counts[document] or not program_document(document_evidence, slot):
                rows.program.plain_documents.append(document)
                continue
            rows.program.documents.append(document)
            if not document_evidence.absent_at(slot):
                rows.positive(rows.row(document), document, document_evidence)
            else:
                rows.avoiding(document, document_evidence)
        programs.append(rows.program)
    return programs


def _per_document_product(bank, events: torch.Tensor, documents: list[int]) -> torch.Tensor:
    """log Σ_v e^{event[e, v]} π_d(v, ·) for each entry's own document `[E, S]`."""
    out = [None] * len(documents)
    for document in sorted(set(documents)):
        at = [i for i, d in enumerate(documents) if d == document]
        table = bank.table[document if bank.table.shape[0] > 1 else 0]
        rows = log_product(events[at].unsqueeze(0), table.unsqueeze(0))[0]
        for k, i in enumerate(at):
            out[i] = rows[k]
    return torch.stack(out)


def leaf_rows(call, banks, leaves, field_index: int, specs) -> torch.Tensor:
    """Leaf rows `[E, S]` of `(document, slot, spec)` entries of one field (`leaf_rows`)."""
    from dre.circuit.call import point_rows, point_set_leaves

    bank = banks[field_index]
    device, states = call.device, call.states
    if not specs:
        return torch.zeros(0, states, dtype=call.dtype, device=device)
    parts: list[torch.Tensor | None] = [None] * len(specs)
    groups: dict[str, list[int]] = {}
    for i, (_, _, spec) in enumerate(specs):
        groups.setdefault(spec[0], []).append(i)
    index = lambda at, k: torch.tensor([specs[i][k] for i in at], device=device)  # noqa: E731
    for kind, at in groups.items():
        d, q = index(at, 0), index(at, 1)
        if kind == "plain":
            rows = leaves[field_index][d, q]
        elif kind == "value":
            v = torch.tensor([specs[i][2][1] for i in at], device=device)
            table = bank.table[d if bank.table.shape[0] > 1 else torch.zeros_like(d), v]
            rows = bank.score()[d, q, v].unsqueeze(1) + table - finite(bank.normaliser[d, q])
        elif kind == "except":
            events = bank.score()[d, q].clone()
            for k, i in enumerate(at):
                events[k, list(specs[i][2][1])] = NEG_INF
            rows = _per_document_product(bank, events, d.tolist()) - finite(bank.normaliser[d, q])
        elif kind == "point":
            rows = point_rows(bank, d, q, [specs[i][2][1] for i in at])
        elif kind == "set":
            rows = point_set_leaves(bank, [(specs[i][0], specs[i][1], specs[i][2][1]) for i in at])
        elif kind == "except_points":
            tokens = call.classes(field_index)
            t = torch.arange(tokens, device=device)
            laws = bank.byte_law.rows(d.repeat_interleave(tokens), q.repeat_interleave(tokens), t.repeat(len(at)))
            laws = laws.reshape(len(at), tokens, -1).clone()
            for k, i in enumerate(at):
                for point in specs[i][2][1]:
                    laws[k, point.token, point.byte] = NEG_INF
            events = bank.score()[d, q] + log_sum(laws, -1)
            rows = _per_document_product(bank, events, d.tolist()) - finite(bank.normaliser[d, q])
        else:
            raise ValueError(f"unknown leaf {kind}")
        for k, i in enumerate(at):
            parts[i] = rows[k]
    return torch.stack(parts)


ROLE_FIELDS = ((1, 2), (3, 4))


def emissions(call, program: SlotProgram, banks, leaves, transfer, gates, norms):
    """Each row's positive log mass at its root `[rows, S]` and the parts the posterior and the
    draws read (`program_emissions`, `chain_kernels.rs:801`)."""
    slot, states = program.slot, call.states
    rows = len(program.row_documents)
    full = lambda: torch.full((rows, states), NEG_INF, dtype=call.dtype, device=call.device)  # noqa: E731
    parts = {}
    entries = program.entries[0]
    specs = [(program.row_documents[row], slot, start) for row, start, _ in entries]
    relation_leaves = leaf_rows(call, banks, leaves, RELATION, specs)
    owners = torch.tensor([row for row, _, _ in entries], dtype=torch.long, device=call.device)
    relation = scatter_log_sum(relation_leaves, owners, rows) if entries else full()
    parts["relation_leaves"] = relation_leaves
    parts["relation"] = relation
    parts["tails"], parts["ends"], parts["starts"], parts["roles"] = [], [], [], []
    for segment, (first, second) in zip((1, 2), ROLE_FIELDS):
        entries = program.entries[segment]
        if not entries:
            empty = torch.zeros(0, states, dtype=call.dtype, device=call.device)
            parts["tails"].append(empty)
            parts["ends"].append(empty)
            parts["starts"].append(empty)
            parts["roles"].append(full())
            continue
        documents = [program.row_documents[row] for row, _, _ in entries]
        start_leaves = leaf_rows(call, banks, leaves, first, [(d, slot, e[1]) for d, e in zip(documents, entries)])
        end_leaves = leaf_rows(call, banks, leaves, second, [(d, slot, e[2]) for d, e in zip(documents, entries)])
        cells = torch.tensor([d * call.slots + slot for d in documents], device=call.device)
        tail = start_leaves + transfer.backward_message(second, end_leaves, gates[cells, second], norms[cells, second])
        root = transfer.backward_message(first, tail, gates[cells, first], norms[cells, first])
        owners = torch.tensor([row for row, _, _ in entries], dtype=torch.long, device=call.device)
        parts["tails"].append(tail)
        parts["ends"].append(end_leaves)
        parts["starts"].append(start_leaves)
        parts["roles"].append(scatter_log_sum(root, owners, rows))
    return relation + parts["roles"][0] + parts["roles"][1], parts
