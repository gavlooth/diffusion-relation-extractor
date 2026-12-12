"""One circuit call: the exact normalised joint of every document's slots and its log normaliser.

The joint of a document with slots `q = 0..Q-1` (`docs/references/circuit_in_python.md` holds each
formula with its Rust source):

    Z = Σ_{z_0..z_{Q-1}} ρ'(z_0) Π_q [K_0(z_{q-1}, z_q)]_{q>0} · (P_q(z_q) + E_q(z_q))

with the fact root state `z_q` of each slot, its positive emission
`P_q(z) = L_R(z) · Σ_{z1} K_1(z, z1) L_s0(z1) Σ_{z2} K_2(z1, z2) L_s1(z2) · (same for the object on edges 3, 4)`
and the local EMPTY emission `E_q(z)`. A leaf is Codpula Eq. (10): the probability, under the value
law `ψ(v) π(v, z) / Σ_v' ψ(v') π(v', z)` of state `z`, of the field's event, with soft evidence
multiplying the event's values. Every quantity is a log mass; −∞ is an exact zero.
"""

from dataclasses import dataclass, field
from functools import cached_property, partial
import os

import torch

from dre.circuit import programs as program_rows
from dre.circuit.evidence import FIELDS, RELATION, ChainEvidence, Hidden, Point, Points, Values, conjunction
from dre.circuit.keyed_end import KeyedEnds
from dre.circuit.log_space import (NEG_INF, finite, log_add, log_product, log_sum, scatter_log_sum, split_shift,
                                  split_slot_shift, take_rows)
from dre.circuit.transfer import Gates, Transfer, forward_slot, initial_law


@dataclass
class ByteLaw:
    """P(byte offset | token) of one endpoint field (`byte_log_law`, `chain_circuit.rs:826`).

    `query` `[D, Q, C]` + `source` `[D, V, C]`, log-softmax over the legal bytes of the token
    (`outside` false). With soft byte evidence (`tilt`), the law is tilted by the canonical factor of
    each byte's boundary: p(b|t) e^{u(b)} / Σ_b' p(b'|t) e^{u(b')}; `partition` is the log of that sum.
    """

    query: torch.Tensor
    source: torch.Tensor
    outside: torch.Tensor
    #: `[D, Q]` rows passing no gradient (fields fixed by the condition, see `ChainCall.conditioned`).
    held: torch.Tensor | None = None
    #: `[D, Q, M + 1]` canonical factor per boundary, last column zero (bytes without a boundary).
    canonical: torch.Tensor | None = None
    #: `[D, V, C]` boundary index of each (token, byte), M where it has none.
    alias: torch.Tensor | None = None
    #: `[D, Q, V]` log Σ_b p(b|t) e^{u(b)}; zero at fields fixed by the condition.
    partition: torch.Tensor | None = None
    _dense: torch.Tensor | None = field(default=None, repr=False)
    _totals: torch.Tensor | None = field(default=None, repr=False)

    def token_totals(self) -> torch.Tensor:
        """log Σ_b of the law per token `[D, Q, V]` (zero where the token has a legal byte)."""
        if self._totals is None:
            self._totals = log_sum(self.dense(), -1)
        return self._totals

    def base_rows(self, d, q, t) -> torch.Tensor:
        """Untilted log law `[E, C]` of the (document, slot, token) triples."""
        logits = take_rows(self.query, d, q) + take_rows(self.source, d, t)
        outside = self.outside[d, t]
        logits = logits.masked_fill(outside, NEG_INF)
        unsupported = outside.all(-1, keepdim=True)
        law = torch.log_softmax(logits.masked_fill(unsupported, 0.0), -1).masked_fill(outside | unsupported, NEG_INF)
        if self.held is not None:
            law = torch.where(self.held[d, q].unsqueeze(-1), law.detach(), law)
        return law

    def rows(self, d, q, t) -> torch.Tensor:
        law = self.base_rows(d, q, t)
        if self.canonical is None:
            return law
        return law + self.factors(d, q, t) - finite(take_rows(self.partition, d, q, t)).unsqueeze(-1)

    def factors(self, d, q, t) -> torch.Tensor:
        """Canonical factor of each byte's boundary `[E, C]`, read by flat index."""
        slots, boundaries = self.canonical.shape[1:]
        at = (d * slots + q).unsqueeze(-1) * boundaries + self.alias[d, t]
        return take_rows(self.canonical.reshape(-1), at)

    def dense_base(self) -> torch.Tensor:
        """The untilted log law `[D, Q, V, C]`, by broadcasting (no gathered copies)."""
        outside = self.outside.unsqueeze(1)  # [D, 1, V, C]
        logits = (self.query.unsqueeze(2) + self.source.unsqueeze(1)).masked_fill(outside, NEG_INF)
        unsupported = outside.all(-1, keepdim=True)
        law = torch.log_softmax(logits.masked_fill(unsupported, 0.0), -1).masked_fill(outside | unsupported, NEG_INF)
        if self.held is not None:
            law = torch.where(self.held.reshape(*self.held.shape, 1, 1), law.detach(), law)
        return law

    def dense_factors(self) -> torch.Tensor:
        """Canonical factor of every (token, byte) `[D, Q, V, C]`."""
        documents, slots = self.canonical.shape[:2]
        tokens, bytes_ = self.alias.shape[1:]
        d = torch.arange(documents, device=self.alias.device).unsqueeze(1)
        return take_rows(self.canonical.transpose(1, 2), d, self.alias.flatten(1)).transpose(1, 2).reshape(
            documents, slots, tokens, bytes_)

    def dense(self) -> torch.Tensor:
        """The log law `[D, Q, V, C]`, formed once per bank."""
        if self._dense is None:
            law = self.dense_base()
            if self.canonical is not None:
                law = law + self.dense_factors() - finite(self.partition).unsqueeze(-1)
            self._dense = law
        return self._dense

    def cell_rows(self, d, q) -> torch.Tensor:
        """The log law of whole slots `[E, V, C]`."""
        return take_rows(self.dense(), d, q)


@dataclass
class Bank:
    """One field's leaf ingredients under a condition (`FieldBank`, `chain_circuit.rs:1238`)."""

    potential: torch.Tensor  # log ψ [D, Q, V]
    soft: torch.Tensor | None  # soft evidence at the condition's hidden fields [D, Q, V]
    table: torch.Tensor  # log π [D|1, V, S]
    normaliser: torch.Tensor  # log Σ_v ψ π [D, Q, S]
    byte_law: ByteLaw | None
    keyed: KeyedEnds | None = None

    def score(self) -> torch.Tensor:
        return self.potential if self.soft is None else self.potential + self.soft


@dataclass
class Conditioned:
    """A call's banks and fixed-field masks under one conditioning evidence list."""

    banks: list[Bank]
    #: per field `[D, Q]`: revealed in the condition (its soft evidence is not applied).
    fixed: list[torch.Tensor]
    condition: list[ChainEvidence]


@dataclass
class Inputs:
    """What one evidence list contributes to every document's recursion (`ChainInputs`)."""

    leaves: list[torch.Tensor]  # 5 × [D, Q, S]
    events: list[torch.Tensor]  # 5 × [D, Q, V_f], shared by posterior queries and draws
    empty: torch.Tensor  # [D, Q, S]
    programs: list[program_rows.SlotProgram | None]
    positive: torch.Tensor  # [D, Q, S] positive emission at each root
    arms: dict = field(default_factory=dict)


@dataclass
class Forward:
    """Every slot's messages, kept for posterior queries and draws (`Forward`)."""

    log_evidence: torch.Tensor  # [D], FP64 scale and local total
    entry: list[torch.Tensor]  # relative message entering slot q after edge 0, [D, S]
    out: list[torch.Tensor]  # relative message after slot q (padding: unchanged), [D, S]
    emission: torch.Tensor  # [D, Q, S]
    shifts: list[torch.Tensor]  # [D] offsets: initial, emission 0, entry 1, emission 1, ...


@dataclass
class ChainCall:
    """The tensors of one call gathered to its chain documents (`ChainCall`, `chain_circuit.rs:329`).

    `D` documents, `Q` slots (past a document's count its last slot repeated and never reached), `V`
    endpoint values of the document's compact axis (tokens, then positive NONE), `S` states, `G`
    gate groups, `C` byte classes.
    """

    counts: list[int]
    potentials: list[torch.Tensor]  # log ψ: relation [D, Q, R], endpoints [D, Q, V]
    tables: list[torch.Tensor]  # log π: [D|1, R, S], [D, V, S]
    gates: torch.Tensor  # transition log gates [D, Q, 1|5, G, G]
    initial_gates: torch.Tensor  # [D, S]
    log_initial: torch.Tensor  # stored log ρ [S]
    log_transition: torch.Tensor  # stored log W [5, S, S]
    groups: int
    no_relation: int
    byte_query: torch.Tensor  # [4, D, Q, C]
    byte_source: torch.Tensor  # [D, V, C]
    byte_outside: torch.Tensor  # [D, V, C] bool
    #: κλ log m per field value, `[D, Q, V_f]`; None at a call without soft evidence.
    soft: list[torch.Tensor] | None = None
    #: canonical byte factors `[4, D, Q, M]` and their boundary map `[D, V, C]` (−1: no boundary).
    canonical: torch.Tensor | None = None
    canonical_alias: torch.Tensor | None = None

    #: Workspace for slot programs and keyed queries; None uses half the device's memory limit.
    program_workspace_bytes: int | None = None
    end_band: torch.Tensor | None = None  # [D, V, W]; None for independent categorical fixtures
    end_prior: torch.Tensor | None = None  # [D, 2, V]
    end_tail: torch.Tensor | None = None  # [2]
    end_feedback_key: torch.Tensor | None = None  # [D, Q, 2], -1 without feedback
    canonical_alias_host: list | None = None
    end_strength: torch.Tensor | None = None  # [2]

    # ---- shape -------------------------------------------------------------------------------
    @property
    def documents(self) -> int:
        return self.potentials[0].shape[0]

    @property
    def slots(self) -> int:
        return self.potentials[0].shape[1]

    @property
    def states(self) -> int:
        return self.log_transition.shape[1]

    def classes(self, field: int) -> int:
        return self.potentials[field].shape[2]

    @property
    def device(self):
        return self.gates.device

    @property
    def dtype(self):
        return self.potentials[0].dtype

    def padded(self) -> torch.Tensor:
        """`[D, Q]` slots past each document's count."""
        counts = torch.tensor(self.counts, device=self.device)
        return torch.arange(self.slots, device=self.device).unsqueeze(0) >= counts.unsqueeze(1)

    def program_workspace(self) -> int:
        """A fixed workspace: changing tile boundaries can change contraction and reduction order."""
        if self.program_workspace_bytes is not None:
            if self.program_workspace_bytes <= 0:
                raise ValueError("program workspace must be positive")
            return self.program_workspace_bytes
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            limit = int(total * torch.cuda.get_per_process_memory_fraction(self.device))
        else:
            limit = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        return max(1, limit // 2)

    # ---- evidence masks ----------------------------------------------------------------------
    @cached_property
    def alias_host(self):
        return self.canonical_alias.tolist() if self.canonical_alias_host is None else self.canonical_alias_host

    @cached_property
    def first_key_count(self):
        return max(source[-1][0] for source in self.alias_host) + 1

    @cached_property
    def _key_points(self):
        documents = []
        for aliases in self.alias_host:
            final = aliases[-1][0] - 1
            keys = {}
            for token, offsets in enumerate(aliases):
                for byte, key in enumerate(offsets):
                    if key >= 0 and key != final:
                        keys.setdefault(key, []).append(Point(token, byte))
            documents.append({key: tuple(points) for key, points in keys.items()})
        return documents

    def key_points(self, document):
        """Legal start aliases by canonical key, excluding the final raw boundary."""
        return self._key_points[document]

    def held_start(self, evidence, document, slot, role):
        """Only an unambiguous canonical start in the condition can enable end evidence."""
        start, end = evidence.fields[slot][1 + 2 * role:3 + 2 * role]
        pairs = evidence.endpoint_pairs(slot, role)
        supplied = evidence.supplied_endpoint_mentions
        if supplied is not None:
            pairs = supplied if pairs is None else set(supplied).intersection(pairs)
        aliases = self.alias_host[document]
        if pairs is not None:
            points = (a for a, b in pairs if program_rows.endpoint_matches(start, a)
                      and program_rows.endpoint_matches(end, b))
        elif isinstance(start, Points):
            points = start.points
        elif isinstance(start, Values):
            points = (Point(t, b) for t in start.values if 0 <= t < len(aliases)
                      for b in range(len(aliases[t])))
        else:
            return None
        final = aliases[-1][0] - 1
        keys = {aliases[p.token][p.byte] for p in points
                if 0 <= p.token < len(aliases) and 0 <= p.byte < len(aliases[p.token])}
        keys.discard(-1)
        keys.discard(final)
        return next(iter(keys)) if len(keys) == 1 else None

    def field_masks(self, evidence: list[ChainEvidence], field: int) -> tuple[torch.Tensor, torch.Tensor]:
        """`revealed [D, Q]` and `allowed [D, Q, V]` of one field (`ChainCall::field_masks`)."""
        documents, slots, classes = self.documents, self.slots, self.classes(field)
        rows = []
        for d, document in enumerate(evidence):
            for q, fields in enumerate(document.fields):
                value = fields[field]
                if isinstance(value, Values):
                    rows.append((d * slots + q, classes))
                    for v in value.values:
                        if v > classes - (1 if field == RELATION else 0):
                            raise ValueError("field value outside its support")
                        if v < classes:
                            if v < -classes:
                                raise IndexError("field value outside its support")
                            rows.append((d * slots + q, v % classes))
                elif isinstance(value, Points):
                    if field == RELATION:
                        raise ValueError("relation evidence uses relation class values")
                    rows.append((d * slots + q, classes))
                    for point in value.points:
                        if not -classes <= point.token < classes:
                            raise IndexError("field value outside its support")
                        rows.append((d * slots + q, point.token % classes))
        revealed = torch.zeros(documents * slots, dtype=torch.bool, device=self.device)
        allowed = torch.zeros(documents * slots, classes + 1, dtype=torch.bool, device=self.device)
        if rows:
            cell, value = torch.tensor(rows, dtype=torch.long, device=self.device).unbind(1)
            revealed[cell] = True
            allowed[cell, value] = True
        return revealed.reshape(documents, slots), allowed[:, :classes].reshape(documents, slots, classes)

    # ---- the condition -----------------------------------------------------------------------
    def conditioned(self, condition: list[ChainEvidence], fixed_without_gradient: bool = False) -> Conditioned:
        """Every field's bank under `condition` (`ChainCall::banks`, `conditioned_bytes`).

        Soft evidence weighs only the fields hidden in the condition. Raw-boundary byte evidence
        (`chain_circuit.rs:1306-1337`): at each hidden endpoint with byte law p and canonical factor u,
        the token's soft factor gains log Σ_b p(b|t) e^{u(b)} and the byte law is tilted by e^{u}.

        `fixed_without_gradient`: the potentials and byte laws of fields revealed in the condition pass
        no gradient — the event likelihood's rule "revealed fields carry no potential gradient (S2 A.1)"
        (`chain_likelihood.rs:69`, `swept_derivatives`: `potential.mask_fill(fixed)` and byte
        derivatives recorded only at hidden fields). The value is unchanged; this is a surrogate
        gradient, not the derivative.
        """
        if len(condition) != self.documents:
            raise ValueError("one condition per chain document")
        fixed = [self.field_masks(condition, f)[0] for f in range(FIELDS)]
        banks = []
        tilt = self.canonical is not None and self.slots > 0 and any(
            isinstance(value, Hidden) for document in condition for fields in document.fields for value in fields[1:])
        keyed = self.end_band is not None
        if keyed:
            alias = self.canonical_alias
            start_outside = self.byte_outside | (alias == alias[:, -1:, :1] - 1)
        for f in range(FIELDS):
            potential = self.potentials[f]
            directed = keyed and f in (2, 4)
            outside = start_outside if keyed and f in (1, 3) else self.byte_outside
            if keyed and f in (1, 3):
                potential = potential.masked_fill(outside.all(-1).unsqueeze(1), NEG_INF)
            if fixed_without_gradient:
                potential = torch.where(fixed[f].unsqueeze(-1), potential.detach(), potential)
            soft = None
            if self.soft is not None:
                soft = self.soft[f].masked_fill(fixed[f].unsqueeze(-1), 0.0)
            law = None
            if f != RELATION:
                law = ByteLaw(self.byte_query[f - 1], self.byte_source, outside,
                              held=fixed[f] if fixed_without_gradient else None)
                if tilt and not directed:
                    partition = self._tilt(law, f, fixed[f])
                    soft = partition if soft is None else soft + partition
            normaliser = potential.new_zeros(*potential.shape[:2], self.states) if directed else log_product(potential, self.tables[f])
            banks.append(Bank(potential, soft, self.tables[f], normaliser, law))
        if keyed:
            keys = [[[-1 if (key := self.held_start(event, d, q, role)) is None else key
                      for role in range(2)] for q in range(event.slots)] + [[-1, -1]] * (self.slots - event.slots)
                    for d, event in enumerate(condition)]
            ends = KeyedEnds(self, banks, keys, fixed)
            banks[2].keyed = banks[4].keyed = ends
        return Conditioned(banks, fixed, condition)

    def _tilt(self, law: "ByteLaw", field: int, fixed: torch.Tensor) -> torch.Tensor:
        canonical = self.canonical[field - 1].masked_fill(fixed.unsqueeze(-1), 0.0)
        documents, slots, boundaries = canonical.shape
        canonical = torch.cat([canonical, canonical.new_zeros(documents, slots, 1)], -1)
        alias = torch.where(self.canonical_alias < 0, torch.full_like(self.canonical_alias, boundaries),
                            self.canonical_alias)
        law.canonical, law.alias = canonical, alias
        base = law.dense_base()
        factors = law.dense_factors()
        # log Σ_b p(b|t) e^{u(b)}; −∞ for a token without a legal byte.
        partition = log_sum(base + factors, -1).masked_fill(fixed.unsqueeze(-1), 0.0)
        law.partition = partition
        return partition

    # ---- leaves of one evidence list ---------------------------------------------------------
    def inputs(self, evidence: list[ChainEvidence], conditioned: Conditioned, transfer: Transfer,
               gated: Gates, retain_program_parts: bool = True,
               programs: list[program_rows.SlotProgram | None] | None = None) -> Inputs:
        """Leaves, EMPTY leaf, slot programs and positive emissions (`ChainCall::inputs_with`)."""
        documents, slots, states = self.documents, self.slots, self.states
        if len(evidence) != documents:
            raise ValueError("one evidence per chain document")
        for document, count in zip(evidence, self.counts):
            if document.slots != count:
                raise ValueError("evidence covers the document slots")
        padded = self.padded()
        if programs is None:
            programs = program_rows.slot_programs(self, evidence)
        ends = conditioned.banks[2].keyed
        plain = () if ends is None else self.keyed_plain_requests(evidence, ends)
        if ends is not None:
            ends.prepare([*plain, *program_rows.keyed_demands(self, programs)])
            plain_values = ends.leaves(plain)
        leaves, events = [], []
        for f in range(FIELDS):
            bank = conditioned.banks[f]
            event, unit = self.leaf_event(bank, evidence, f, padded)
            events.append(event)
            if bank.keyed is not None:
                at = [i for i, request in enumerate(plain) if request[2] == f // 2 - 1]
                leaf = bank.normaliser
                if at:
                    cells = torch.tensor([plain[i][0] * slots + plain[i][1] for i in at], device=self.device)
                    leaf = leaf.reshape(-1, states).index_copy(0, cells, plain_values[at]).reshape_as(leaf)
                leaves.append(leaf)
                continue
            hidden = all(isinstance(fields[f], Hidden) for document in evidence for fields in document.fields)
            if f != RELATION and bank.soft is None and hidden:
                total = bank.normaliser
            else:
                total = log_product(event, bank.table)
            leaf = (total - finite(bank.normaliser)).masked_fill(unit.unsqueeze(-1), 0.0)
            leaves.append(self._with_point_leaves(leaf, bank, evidence, f))
        empty = self.empty_leaves(evidence, conditioned.banks)
        positive, arms = self.positive_emissions(leaves, conditioned.banks, programs, transfer, gated,
                                                retain_program_parts)
        return Inputs(leaves, events, empty, programs, positive, arms)

    def keyed_plain_requests(self, evidence, ends):
        requests = []
        for d, document in enumerate(evidence):
            for q, fields in enumerate(document.fields):
                for role in range(2):
                    event = program_rows.end_event_spec(fields[2 + 2 * role])
                    key = self.held_start(document, d, q, role)
                    if key is not None and not ends.unit(request := (d, q, role, key, event)):
                        requests.append(request)
        return requests

    def prepare_partitions(self, evidence_lists, conditioned):
        partitions = [program_rows.slot_programs(self, evidence) for evidence in evidence_lists]
        ends = conditioned.banks[2].keyed
        if ends is not None:
            demands = []
            for evidence, programs in zip(evidence_lists, partitions, strict=True):
                demands.extend(self.keyed_plain_requests(evidence, ends))
                demands.extend(program_rows.keyed_demands(self, programs))
            ends.prepare(demands)
        return partitions

    def leaf_event(self, bank: Bank, evidence, field: int, padded: torch.Tensor):
        """The event's value weights (log ψ, −∞ outside a revealed set, plus soft evidence) and the
        slots whose leaf is one (`ChainCall::leaf_event`, `chain_circuit.rs:1508`)."""
        revealed, allowed = self.field_masks(evidence, field)
        event = bank.potential.masked_fill(revealed.unsqueeze(-1) & ~allowed, NEG_INF)
        if field == RELATION:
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

    def empty_leaves(self, evidence, banks: list[Bank]) -> torch.Tensor:
        """Local EMPTY: relation `no_relation` by Eq. (10) with its soft factor, every endpoint
        inactive (`ChainCall::empty_leaves`, `chain_circuit.rs:1524`)."""
        bank = banks[RELATION]
        empty = self.no_relation
        tables = bank.table[:, empty, :].unsqueeze(1)  # [D|1, 1, S]
        leaf = bank.potential[:, :, empty:empty + 1] + tables - finite(bank.normaliser)
        if bank.soft is not None:
            leaf = leaf + bank.soft[:, :, empty:empty + 1]
        blocked = torch.zeros(self.documents, self.slots, dtype=torch.bool)
        for d in range(self.documents):
            for q in range(self.slots):
                if q >= self.counts[d]:
                    blocked[d, q] = True
                    continue
                document = evidence[d]
                if any(document.endpoint_pairs(q, role) is not None for role in range(2)):
                    blocked[d, q] = True
                    continue
                for f, value in enumerate(document.fields[q]):
                    inactive = self.no_relation if f == RELATION else self.classes(f)
                    if isinstance(value, Points) or (isinstance(value, Values) and inactive not in value.values):
                        blocked[d, q] = True
        return leaf.masked_fill(blocked.to(self.device).unsqueeze(-1), NEG_INF)

    # ---- emissions ---------------------------------------------------------------------------
    def positive_emissions(self, leaves, banks, programs, transfer: Transfer, gated: Gates,
                           retain_program_parts: bool = True):
        """The positive emission of every root (`batched_plain`, `program_emissions`).

        A role arm (subject: edges 1, 2; object: edges 3, 4) is
        `B_e1(L_start + B_e2(L_end))` with `B_e(y)(z) = log Σ_z' K_e(z, z') e^{y(z')}`.
        """
        documents, slots, states = self.documents, self.slots, self.states
        cells = documents * slots
        gates = gated.expanded().reshape(cells, 5, self.groups, self.groups)
        norms = gated.norm.reshape(cells, 5, states)
        flat = [leaf.reshape(cells, states) for leaf in leaves]
        tails, roles = [], []
        for start in (1, 3):
            tail = flat[start] + transfer.backward_message(start + 1, flat[start + 1], gates[:, start + 1], norms[:, start + 1])
            tails.append(tail)
            roles.append(transfer.backward_message(start, tail, gates[:, start], norms[:, start]))
        positive = (flat[RELATION] + roles[0] + roles[1]).reshape(documents, slots, states)
        arms = {"tails": tails, "roles": roles, "programs": None}
        if any(program is not None for program in programs):
            if retain_program_parts:
                found = program_rows.emissions(self, programs, banks, leaves, transfer, gates, norms)
                arms["programs"] = found
                cells_at = found.cells.unique()
                per_cell = scatter_log_sum(found.masses, found.cells, cells)[cells_at]
            else:
                cells_at, per_cell = program_rows.likelihood_emissions(
                    self, programs, banks, leaves, transfer, gates, norms, self.program_workspace())
            positive = positive.reshape(cells, states).index_copy(0, cells_at, per_cell)
            positive = positive.reshape(documents, slots, states)
        return positive, arms

    # ---- the recursion -----------------------------------------------------------------------
    def transfer(self, flow: torch.Tensor | None = None) -> Transfer:
        return Transfer(self.log_transition, self.groups, flow)

    def forward(self, inputs: Inputs, transfer: Transfer, gated: Gates,
                initial_flow: torch.Tensor | None = None,
                boundary: tuple[torch.Tensor, torch.Tensor] | None = None) -> Forward:
        """The partition function of every document (`forward_inner`, `chain_kernels.rs:1032`).

        Slot 0 starts from the gated initial law; slot q > 0 enters through edge 0 of its own gates.
        A padded slot is an identity, never a transition. With `boundary = (start, end)` `[D, S]`
        each document is a stretch of a longer chain: its first root receives `start` and its last
        slot meets `end` (`Boundary`, `chain_kernels.rs:367`).
        """
        if self.slots == 0:
            return Forward(inputs.empty.new_zeros(self.documents, dtype=torch.float64), [], [], inputs.empty, [])
        start, start_shift, emission = self._start_forward(inputs, initial_flow, boundary)
        entry, out, shifts = self._walk_forward(transfer, gated, self.padded(), start, start_shift, emission)
        return self._finish_forward(entry, out, shifts, emission, boundary)

    def _start_forward(self, inputs, initial_flow, boundary):
        x = initial_law(self.log_initial, self.initial_gates) if boundary is None else boundary[0]
        if initial_flow is not None:
            x = x + initial_flow
        x, start_shift = split_shift(x)
        return x, start_shift, log_add(inputs.positive, inputs.empty)

    @staticmethod
    def _walk_forward(transfer, gated, padded, x, start_shift, emission):
        axes = (gated.log[:, :, 0], gated.norm[:, :, 0], emission, padded)
        move = partial(transfer.forward_message, 0)
        entry, out, shifts = [], [], [start_shift]
        for q, (gate, norm, local, pad) in enumerate(zip(*(axis.unbind(1) for axis in axes), strict=True)):
            if q > 0:
                root, x, before_scale, shift = forward_slot(move, x, gate, norm, local, pad)
                shifts.append(before_scale)
            else:
                root = x
                x, shift = split_slot_shift(x, pad, emission=local, previous=x)
            entry.append(root)
            shifts.append(shift)
            out.append(x)
        return entry, out, shifts

    @staticmethod
    def _finish_forward(entry, out, shifts, emission, boundary):
        x = out[-1]
        scale = torch.stack(shifts, 1).sum(1, dtype=torch.float64)
        if boundary is not None:
            end, shift = split_shift(boundary[1])
            x = x + end
            scale = scale + shift
        return Forward(scale + log_sum(x, -1), entry, out, emission, shifts)

    def log_evidence_under(self, evidence: list[ChainEvidence], condition: list[ChainEvidence],
                           fixed_without_gradient: bool = False, flows=None) -> torch.Tensor:
        """log Z of `evidence` with the soft evidence of `condition` (`log_evidence_under`) `[D]`."""
        conditioned = self.conditioned(condition, fixed_without_gradient)
        return self.log_evidence_conditioned(evidence, conditioned, flows)

    def log_evidence_conditioned(self, evidence, conditioned: Conditioned, flows=None, programs=None) -> torch.Tensor:
        initial_flow, transition_flow = flows if flows is not None else (None, None)
        transfer = self.transfer(transition_flow)
        gated = transfer.gated(self.gates)
        inputs = self.inputs(evidence, conditioned, transfer, gated, retain_program_parts=False, programs=programs)
        return self.forward(inputs, transfer, gated, initial_flow).log_evidence

    def log_evidence(self, evidence: list[ChainEvidence]) -> torch.Tensor:
        """ℓ(e) = log P(e) per document, attached to every input (`chain_likelihood.rs:863`)."""
        return self.log_evidence_under(evidence, evidence)

    def event_nll(self, target: list[ChainEvidence], condition: list[ChainEvidence]) -> torch.Tensor:
        """−log P(target | condition) = ℓ(condition) − ℓ(target ∧ condition) per document (`event_nll`)."""
        conditioned = self.conditioned(condition, fixed_without_gradient=True)
        joint = [conjunction(t, c) for t, c in zip(target, condition)]
        cp, jp = self.prepare_partitions([condition, joint], conditioned)
        denominator = self.log_evidence_conditioned(condition, conditioned, programs=cp)
        numerator = self.log_evidence_conditioned(joint, conditioned, programs=jp)
        return (denominator - numerator).to(self.dtype)

    def training_event_nll(self, target, condition, forward=None):
        """Training's two conditional objectives under one law (`training_event_nll`).

        `forward = (forward_target, rows)` adds the forward-hidden score on the listed documents;
        it is zero elsewhere.
        """
        conditioned = self.conditioned(condition, fixed_without_gradient=True)
        rows = () if forward is None else forward[1]
        joint = [conjunction(t, c) for t, c in zip(target, condition)]
        events = [condition, joint]
        if rows:
            events.append([conjunction(t, c) for t, c in zip(forward[0], condition)])
        partitions = self.prepare_partitions(events, conditioned)
        denominator = self.log_evidence_conditioned(condition, conditioned, programs=partitions[0])
        primary = (denominator - self.log_evidence_conditioned(joint, conditioned, programs=partitions[1])).to(self.dtype)
        if forward is None:
            return primary, None
        extra = torch.zeros_like(primary)
        if rows:
            score = denominator - self.log_evidence_conditioned(events[2], conditioned, programs=partitions[2])
            listed = torch.tensor(rows, device=self.device)
            extra = extra.index_copy(0, listed, score[listed].to(self.dtype))
        return primary, extra

    def flow_leaves(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero log-ω perturbations whose gradients are the Eq. (9) flows."""
        states = self.states
        return (torch.zeros(states, dtype=self.dtype, device=self.device, requires_grad=True),
                torch.zeros(5, states, states, dtype=self.dtype, device=self.device, requires_grad=True))

    def weighted_flows(self, evidence, condition, weights) -> tuple[torch.Tensor, torch.Tensor]:
        """Σ_d weight_d ∂ log Z(evidence_d)/∂ log ω with every local normaliser held (`weighted_flows`):
        the expected initial states `[S]` and edge counts `[5, S, S]`."""
        with torch.enable_grad():
            call = self.detached()
            leaves = call.flow_leaves()
            log_z = call.log_evidence_under(evidence, condition, flows=leaves)
            weight = torch.as_tensor(weights, dtype=log_z.dtype, device=log_z.device)
            initial, transition = torch.autograd.grad((log_z * weight).sum(), leaves, allow_unused=True,
                                                      materialize_grads=True)
        return initial, transition

    def flows(self, target, condition, weights):
        """F⁺ from target ∧ condition and F⁻ from the condition (S2 Algorithm 2), `(positive, negative)`."""
        joint = [conjunction(t, c) for t, c in zip(target, condition)]
        return self.weighted_flows(joint, condition, weights), self.weighted_flows(condition, condition, weights)

    def reach(self, evidence, weights):
        """The model's own reach (S2 F.2 Eq. (27)): the flows of unconditioned evidence."""
        return self.weighted_flows(evidence, evidence, weights)

    def document(self, row: int) -> "ChainCall":
        """View one document's actual slots for a diagnostic on its saved frame."""
        own = slice(row, row + 1)
        slots = slice(None, self.counts[row])
        return ChainCall(
            counts=[self.counts[row]], potentials=[p[own, slots] for p in self.potentials],
            tables=[t[own] if t.shape[0] > 1 else t for t in self.tables],
            gates=self.gates[own, slots], initial_gates=self.initial_gates[own], log_initial=self.log_initial,
            log_transition=self.log_transition, groups=self.groups, no_relation=self.no_relation,
            byte_query=self.byte_query[:, own, slots], byte_source=self.byte_source[own], byte_outside=self.byte_outside[own],
            soft=None if self.soft is None else [s[own, slots] for s in self.soft],
            canonical=None if self.canonical is None else self.canonical[:, own, slots],
            canonical_alias=None if self.canonical_alias is None else self.canonical_alias[own],
            end_band=None if self.end_band is None else self.end_band[own],
            end_prior=None if self.end_prior is None else self.end_prior[own],
            end_tail=self.end_tail, end_strength=self.end_strength,
            end_feedback_key=None if self.end_feedback_key is None else self.end_feedback_key[own, slots],
            canonical_alias_host=None if self.end_band is None else self.alias_host[own],
            program_workspace_bytes=self.program_workspace_bytes,
        )

    def picked_slots(self, document: int, slots: torch.Tensor) -> "ChainCall":
        """One chain document per requested slot, sharing one source's tables and bytes."""
        rows = len(slots)
        own = slice(document, document + 1)

        def pick(tensor):
            return tensor[document, slots].unsqueeze(1)

        def shared(tensor):
            return tensor[own].expand(rows, *tensor.shape[1:])

        return ChainCall(
            counts=[1] * rows, potentials=[pick(p) for p in self.potentials],
            tables=[t if t.shape[0] == 1 else t[own] for t in self.tables],
            gates=pick(self.gates), initial_gates=shared(self.initial_gates), log_initial=self.log_initial,
            log_transition=self.log_transition, groups=self.groups, no_relation=self.no_relation,
            byte_query=self.byte_query[:, document, slots].unsqueeze(2),
            byte_source=shared(self.byte_source), byte_outside=shared(self.byte_outside),
            program_workspace_bytes=self.program_workspace_bytes,
            soft=None if self.soft is None else [pick(s) for s in self.soft],
            canonical=None if self.canonical is None else self.canonical[:, document, slots].unsqueeze(2),
            canonical_alias=None if self.canonical_alias is None else shared(self.canonical_alias),
            end_band=None if self.end_band is None else shared(self.end_band),
            end_prior=None if self.end_prior is None else shared(self.end_prior),
            end_tail=self.end_tail, end_strength=self.end_strength,
            end_feedback_key=None if self.end_feedback_key is None else pick(self.end_feedback_key),
            canonical_alias_host=None if self.end_band is None else [self.alias_host[document]] * rows,
        )

    def detached(self) -> "ChainCall":
        def plain(value):
            if isinstance(value, torch.Tensor):
                return value.detach()
            if isinstance(value, list):
                return [plain(item) for item in value]
            return value
        return ChainCall(**{name: plain(getattr(self, name)) for name in self.__dataclass_fields__})


def point_rows(bank: Bank, d, q, points) -> torch.Tensor:
    """Leaf rows `[P, S]` of single exact points: ψ(t) + soft(t) + log p(b|t) + log π(t, ·) − log n
    (`endpoint_value_rows`, `chain_kernels.rs:581`)."""
    t, b = torch.tensor([(p.token, p.byte) for p in points], dtype=torch.long,
                        device=bank.potential.device).reshape(-1, 2).unbind(1)
    return _point_rows(bank, d, q, t, b)


def _point_rows(bank, d, q, t, b):
    score = take_rows(bank.score(), d, q, t)
    law = bank.byte_law.rows(d, q, t).gather(1, b.unsqueeze(1)).squeeze(1)
    table = take_rows(bank.table, d if bank.table.shape[0] > 1 else torch.zeros_like(d), t)
    return (score + law).unsqueeze(1) + table - finite(take_rows(bank.normaliser, d, q))


def point_set_leaves(bank: Bank, entries) -> torch.Tensor:
    """Sum leaves `[E, S]` over each set's distinct points (`chain_partial.rs:60`).

    An empty set has no mass. Points are canonicalized when constructing the event.
    """
    device = bank.potential.device
    indices = [(entry, document, slot, point.token, point.byte)
               for entry, (document, slot, points) in enumerate(entries) for point in points]
    states = bank.normaliser.shape[-1]
    if not indices:
        return torch.full((len(entries), states), NEG_INF, dtype=bank.normaliser.dtype, device=device)
    owners, d, q, t, b = torch.tensor(indices, dtype=torch.long, device=device).unbind(1)
    return scatter_log_sum(_point_rows(bank, d, q, t, b), owners, len(entries))
