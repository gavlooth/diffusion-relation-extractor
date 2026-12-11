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

from torch.utils.checkpoint import checkpoint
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

    def add(self, document: int, evidence: ChainEvidence) -> None:
        if not program_document(evidence, self.slot):
            self.program.plain_documents.append(document)
            return
        self.program.documents.append(document)
        if evidence.absent_at(self.slot):
            self.avoiding(document, evidence)
        else:
            self.positive(self.row(document), document, evidence)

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
            if slot < call.counts[document]:
                rows.add(document, document_evidence)
            else:
                rows.program.plain_documents.append(document)
        programs.append(rows.program)
    return programs


def picked_program(call, evidence: ChainEvidence) -> SlotProgram | None:
    """Compile one projected slot before sizing its query batch."""
    if not program_document(evidence, 0):
        return None
    builder = _Rows(call, 0)
    builder.add(0, evidence)
    return builder.program


def join_picked_programs(parts: list[SlotProgram | None]) -> SlotProgram | None:
    if not any(parts):
        return None
    combined = SlotProgram(0)
    for d, part in enumerate(parts):
        if part is None:
            combined.plain_documents.append(d)
            continue
        combined.documents.append(d)
        offset = len(combined.row_documents)
        combined.row_documents.extend([d] * len(part.row_documents))
        for out, entries in zip(combined.entries, part.entries):
            out.extend((offset + row, a, b) for row, a, b in entries)
    return combined


def _in_order(parts: list[tuple[list[int], torch.Tensor]], count: int) -> torch.Tensor:
    """Rows computed in groups, put back in entry order: group `(entries, rows)`."""
    if len(parts) == 1:
        return parts[0][1]
    inverse = [0] * count
    for position, entry in enumerate(i for entries, _ in parts for i in entries):
        inverse[entry] = position
    rows = torch.cat([rows for _, rows in parts])
    return rows[torch.tensor(inverse, dtype=torch.long, device=rows.device)]


def _per_document_product(bank, events: torch.Tensor, documents: list[int]) -> torch.Tensor:
    """log Σ_v e^{event[e, v]} π_d(v, ·) for each entry's own document `[E, S]`."""
    if bank.table.shape[0] == 1:
        return log_product(events.unsqueeze(0), bank.table)[0]
    parts = []
    for document in sorted(set(documents)):
        at = [i for i, d in enumerate(documents) if d == document]
        table = bank.table[document if bank.table.shape[0] > 1 else 0]
        parts.append((at, log_product(events[at].unsqueeze(0), table.unsqueeze(0))[0]))
    return _in_order(parts, len(documents))


def _leaf_rows(call, banks, leaves, field_index: int, specs) -> torch.Tensor:
    """Leaf rows `[E, S]` of `(document, slot, spec)` entries of one field (`leaf_rows`)."""
    from dre.circuit.call import point_rows, point_set_leaves

    bank = banks[field_index]
    device, states = call.device, call.states
    if not specs:
        return torch.zeros(0, states, dtype=call.dtype, device=device)
    parts: list[tuple[list[int], torch.Tensor]] = []
    groups: dict[str, list[int]] = {}
    for i, (_, _, spec) in enumerate(specs):
        groups.setdefault(spec[0], []).append(i)
    documents, slots = torch.tensor([(d, q) for d, q, _ in specs], dtype=torch.long, device=device).unbind(1)
    for kind, at in groups.items():
        picked = torch.tensor(at, dtype=torch.long, device=device)
        d, q = documents[picked], slots[picked]
        if kind == "plain":
            rows = leaves[field_index][d, q]
        elif kind == "value":
            v = torch.tensor([specs[i][2][1] for i in at], device=device)
            table = bank.table[d if bank.table.shape[0] > 1 else torch.zeros_like(d), v]
            rows = bank.score()[d, q, v].unsqueeze(1) + table - finite(bank.normaliser[d, q])
        elif kind == "except":
            excluded = [(k, v) for k, i in enumerate(at) for v in specs[i][2][1]]
            events = bank.score()[d, q]
            if excluded:
                row, value = torch.tensor(excluded, dtype=torch.long, device=device).unbind(1)
                events[row, value] = NEG_INF
            rows = _per_document_product(bank, events, [specs[i][0] for i in at]) - finite(bank.normaliser[d, q])
        elif kind == "point":
            rows = point_rows(bank, d, q, [specs[i][2][1] for i in at])
        elif kind == "set":
            rows = point_set_leaves(bank, [(specs[i][0], specs[i][1], specs[i][2][1]) for i in at])
        elif kind == "except_points":
            # Each token's byte mass, recomputed only at the tokens with an excluded byte.
            # A normalized byte law sums to one at every supported token. Do not materialize
            # or cache its dense [D, Q, V, C] tensor inside a recomputed program tile.
            events = bank.score()[d, q].masked_fill(bank.byte_law.outside[d].all(-1), NEG_INF)
            cells = sorted({(k, point.token) for k, i in enumerate(at) for point in specs[i][2][1]})
            if cells:
                k, t = torch.tensor(cells, dtype=torch.long, device=device).unbind(1)
                place = {cell: n for n, cell in enumerate(cells)}
                hit = [(place[(k_, point.token)], point.byte) for k_, i in enumerate(at) for point in specs[i][2][1]]
                where = torch.tensor(hit, dtype=torch.long, device=device).T
                laws = bank.byte_law.rows(d[k], q[k], t)
                laws[tuple(where)] = NEG_INF
                events = events.index_put((k, t), bank.score()[d[k], q[k], t] + log_sum(laws, -1))
            rows = _per_document_product(bank, events, [specs[i][0] for i in at]) - finite(bank.normaliser[d, q])
        else:
            raise ValueError(f"unknown leaf {kind}")
        parts.append((at, rows))
    return _in_order(parts, len(specs))


def _unique(items):
    unique, inverse, places = [], [], {}
    for item in items:
        if item not in places:
            places[item] = len(unique)
            unique.append(item)
        inverse.append(places[item])
    return unique, inverse


def leaf_rows(call, banks, leaves, field_index: int, specs) -> torch.Tensor:
    """Identical events at the same document and slot share their contraction."""
    unique, inverse = _unique(specs)
    rows = _leaf_rows(call, banks, leaves, field_index, unique)
    return rows[torch.tensor(inverse, dtype=torch.long, device=call.device)]


ROLE_FIELDS = ((1, 2), (3, 4))


@dataclass
class ProgramEmissions:
    """Every program slot's rows contracted at once (`program_emissions`, `chain_kernels.rs:801`).

    Rows and segment entries are numbered over all programs in slot order; each program's rows and
    entries are contiguous, at `rows[slot]` and `entries[slot][segment]`.
    """

    masses: torch.Tensor  # [rows, S] positive log mass of each row at its root
    cells: torch.Tensor  # [rows] the row's cell d·Q + slot
    relation: torch.Tensor  # [rows, S]
    roles: list[torch.Tensor]  # 2 × [rows, S]
    relation_leaves: torch.Tensor  # [E0, S]
    starts: list[torch.Tensor]  # 2 × [E, S] start leaf of each role entry
    ends: list[torch.Tensor]  # 2 × [E, S]
    tails: list[torch.Tensor]  # 2 × [E, S] start leaf + B(end leaf)
    rows: dict
    entries: dict

    def of(self, slot: int) -> dict:
        """The parts of one slot's program in its own row and entry order."""
        rows = self.rows[slot]
        entries = self.entries[slot]
        return {"relation": self.relation[rows], "roles": [role[rows] for role in self.roles],
                "relation_leaves": self.relation_leaves[entries[0]],
                "starts": [self.starts[k][entries[k + 1]] for k in range(2)],
                "ends": [self.ends[k][entries[k + 1]] for k in range(2)],
                "tails": [self.tails[k][entries[k + 1]] for k in range(2)]}


def emissions(call, programs, banks, leaves, transfer, gates, norms, cell_at=None) -> ProgramEmissions:
    """The positive log mass of every row of every slot program, contracted in one pass per field."""
    device, states, slots = call.device, call.states, call.slots
    row_cells, rows, entries = [], {}, {}
    segments: list[list[tuple]] = [[], [], []]
    for program in programs:
        if program is None:
            continue
        offset = len(row_cells)
        row_cells.extend(d * slots + program.slot for d in program.row_documents)
        rows[program.slot] = slice(offset, len(row_cells))
        entries[program.slot] = []
        for segment in range(3):
            start = len(segments[segment])
            for row, first, second in program.entries[segment]:
                segments[segment].append((offset + row, program.row_documents[row], program.slot, first, second))
            entries[program.slot].append(slice(start, len(segments[segment])))
    count = len(row_cells)
    full = lambda: torch.full((count, states), NEG_INF, dtype=call.dtype, device=device)  # noqa: E731
    empty = torch.zeros(0, states, dtype=call.dtype, device=device)
    owners = lambda segment: torch.tensor([e[0] for e in segments[segment]], dtype=torch.long, device=device)  # noqa: E731
    relation_leaves = leaf_rows(call, banks, leaves, RELATION, [(e[1], e[2], e[3]) for e in segments[0]])
    relation = scatter_log_sum(relation_leaves, owners(0), count) if segments[0] else full()
    roles, starts, ends, tails = [], [], [], []
    for segment, (first, second) in zip((1, 2), ROLE_FIELDS):
        found = segments[segment]
        if not found:
            roles.append(full())
            starts.append(empty)
            ends.append(empty)
            tails.append(empty)
            continue
        unique, inverse = _unique([(e[1], e[2], e[3], e[4]) for e in found])
        start_leaves = leaf_rows(call, banks, leaves, first, [(d, q, a) for d, q, a, _ in unique])
        end_leaves = leaf_rows(call, banks, leaves, second, [(d, q, b) for d, q, _, b in unique])
        cells = [d * slots + q for d, q, _, _ in unique]
        if cell_at is not None:
            cells = [cell_at[cell] for cell in cells]
        cells = torch.tensor(cells, device=device)
        tail = start_leaves + transfer.backward_message(second, end_leaves, gates[cells, second], norms[cells, second])
        root = transfer.backward_message(first, tail, gates[cells, first], norms[cells, first])
        inverse = torch.tensor(inverse, dtype=torch.long, device=device)
        start_leaves, end_leaves, tail, root = (part[inverse] for part in (start_leaves, end_leaves, tail, root))
        roles.append(scatter_log_sum(root, owners(segment), count))
        starts.append(start_leaves)
        ends.append(end_leaves)
        tails.append(tail)
    return ProgramEmissions(relation + roles[0] + roles[1], torch.tensor(row_cells, dtype=torch.long, device=device),
                            relation, roles, relation_leaves, starts, ends, tails, rows, entries)


def _document_programs(programs):
    """Keep each document-slot's rows together so their sum stays inside the checkpoint."""
    for program in programs:
        if program is None:
            continue
        for document in program.documents:
            selected = [r for r, d in enumerate(program.row_documents) if d == document]
            row_at = {r: i for i, r in enumerate(selected)}
            yield SlotProgram(
                program.slot, documents=[document], row_documents=[document] * len(selected),
                entries=[[(row_at[r], a, b) for r, a, b in entries if r in row_at]
                         for entries in program.entries])



def point_bytes(call) -> int:
    index = torch.iinfo(torch.long).bits // 8
    return call.potentials[0].element_size() * (5 * call.states + 4 * call.byte_source.shape[-1]) + 5 * index


def program_bytes(call, program: SlotProgram) -> int:
    """Estimate live tensors for the actual compiled rows, including gathered sparse bytes."""
    element = call.potentials[0].element_size()
    entries = sum(map(len, program.entries))
    sparse = sum(
        len(spec[1]) if spec[0] in ("set", "except_points") else 1 if spec[0] == "point" else 0
        for segment in program.entries[1:] for _, a, b in segment for spec in (a, b)
    )
    point = point_bytes(call)
    # Grouped products, gates, states, and full-width token reductions for complement entries.
    return element * (entries * (12 * call.groups * call.states + 8 * call.states
                                 + 2 * call.groups**2 + 2 * call.classes(1))
                      + 6 * len(program.row_documents) * call.states) + sparse * point


def likelihood_emissions(call, programs, banks, leaves, transfer, gates, norms, workspace_bytes):
    """Exact program masses, recomputing leaves and arm products during backward.

    Complete document-slot programs are packed by their estimated live workspace. The estimate
    counts both arm products' grouped intermediates, entry leaves, gates and row sums in bytes.
    No entry leaves or tails survive a tile's forward pass; posterior queries still request them
    through `emissions`. A single document-slot is the smallest tile.
    """

    tiles, tile, used = [], [], 0
    for program in _document_programs(programs):
        needed = program_bytes(call, program)
        if tile and used + needed > workspace_bytes:
            tiles.append(tile)
            tile, used = [], 0
        tile.append(program)
        used += needed
    if tile:
        tiles.append(tile)
    cells, masses = [], []
    for tile in tiles:
        tile_cells = [program.documents[0] * call.slots + program.slot for program in tile]
        cells.extend(tile_cells)
        at = {cell: i for i, cell in enumerate(tile_cells)}
        selected = torch.tensor(tile_cells, dtype=torch.long, device=call.device)
        tile_gates, tile_norms = gates[selected], norms[selected]
        # Bind the Python metadata: backward runs after this loop has advanced.
        def contract(gates, norms, tile=tile, at=at, tile_cells=tile_cells):
            found = emissions(call, tile, banks, leaves, transfer, gates, norms, at)
            owners = torch.tensor([at[d * call.slots + program.slot]
                                   for program in tile for d in program.row_documents],
                                  dtype=torch.long, device=call.device)
            return scatter_log_sum(found.masses, owners, len(tile_cells))

        masses.append(checkpoint(contract, tile_gates, tile_norms, use_reentrant=False, preserve_rng_state=False)
                      if torch.is_grad_enabled() else contract(tile_gates, tile_norms))
    return (torch.tensor(cells, dtype=torch.long, device=call.device), torch.cat(masses))
