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
import os

import torch

from dre.circuit import programs as program_rows
from dre.circuit.evidence import FIELDS, RELATION, ChainEvidence, Hidden, Points, Values, conjunction
from dre.circuit.log_space import NEG_INF, finite, log_add, log_product, log_sum, scatter_log_sum
from dre.circuit.transfer import Transfer, initial_law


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
        logits = self.query[d, q] + self.source[d, t]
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
        return law + self.factors(d, q, t) - finite(self.partition[d, q, t]).unsqueeze(-1)

    def factors(self, d, q, t) -> torch.Tensor:
        """Canonical factor of each byte's boundary `[E, C]`, read by flat index."""
        slots, boundaries = self.canonical.shape[1:]
        at = (d * slots + q).unsqueeze(-1) * boundaries + self.alias[d, t]
        return self.canonical.reshape(-1)[at]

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
        documents, slots, _ = self.canonical.shape
        tokens, bytes_ = self.alias.shape[1:]
        index = self.alias.reshape(documents, 1, tokens * bytes_).expand(documents, slots, -1)
        return torch.gather(self.canonical, 2, index).reshape(documents, slots, tokens, bytes_)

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
        return self.dense()[d, q]


@dataclass
class Bank:
    """One field's leaf ingredients under a condition (`FieldBank`, `chain_circuit.rs:1238`)."""

    potential: torch.Tensor  # log ψ [D, Q, V]
    soft: torch.Tensor | None  # soft evidence at the condition's hidden fields [D, Q, V]
    table: torch.Tensor  # log π [D|1, V, S]
    normaliser: torch.Tensor  # log Σ_v ψ π [D, Q, S]
    byte_law: ByteLaw | None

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

    log_evidence: torch.Tensor  # [D]
    entry: list[torch.Tensor]  # message entering slot q's root after edge 0, [D, S]
    out: list[torch.Tensor]  # message after slot q's emission (padding: unchanged), [D, S]
    emission: torch.Tensor  # [D, Q, S]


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

    #: Temporary workspace available for recomputed slot programs; None uses available host/device memory.
    program_workspace_bytes: int | None = None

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
        """Half the currently available process/device memory, unless the caller gave a budget."""
        if self.program_workspace_bytes is not None:
            if self.program_workspace_bytes <= 0:
                raise ValueError("program workspace must be positive")
            return self.program_workspace_bytes
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            limit = int(total * torch.cuda.get_per_process_memory_fraction(self.device))
            allocated = torch.cuda.memory_allocated(self.device)
            reusable = torch.cuda.memory_reserved(self.device) - allocated
            return max(1, min(free + reusable, limit - allocated) // 2)
        return max(1, os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 2)

    def edge_gates(self) -> torch.Tensor:
        """`[D, Q, 5, G, G]`: a single gate bank is shared by all five edges."""
        documents, slots, edges, groups, _ = self.gates.shape
        return self.gates.expand(documents, slots, 5, groups, groups) if edges == 1 else self.gates

    # ---- evidence masks ----------------------------------------------------------------------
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
        for f in range(FIELDS):
            potential = self.potentials[f]
            if fixed_without_gradient:
                potential = torch.where(fixed[f].unsqueeze(-1), potential.detach(), potential)
            soft = None
            if self.soft is not None:
                soft = self.soft[f].masked_fill(fixed[f].unsqueeze(-1), 0.0)
            law = None
            if f != RELATION:
                law = ByteLaw(self.byte_query[f - 1], self.byte_source, self.byte_outside,
                              held=fixed[f] if fixed_without_gradient else None)
                if tilt:
                    partition = self._tilt(law, f, fixed[f])
                    soft = partition if soft is None else soft + partition
            normaliser = log_product(potential, self.tables[f])
            banks.append(Bank(potential, soft, self.tables[f], normaliser, law))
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
               normalisers: torch.Tensor, retain_program_parts: bool = True) -> Inputs:
        """Leaves, EMPTY leaf, slot programs and positive emissions (`ChainCall::inputs_with`)."""
        documents, slots, states = self.documents, self.slots, self.states
        if len(evidence) != documents:
            raise ValueError("one evidence per chain document")
        for document, count in zip(evidence, self.counts):
            if document.slots != count:
                raise ValueError("evidence covers the document slots")
        padded = self.padded()
        leaves, events = [], []
        for f in range(FIELDS):
            bank = conditioned.banks[f]
            event, unit = self.leaf_event(bank, evidence, f, padded)
            events.append(event)
            hidden = all(isinstance(fields[f], Hidden) for document in evidence for fields in document.fields)
            if f != RELATION and bank.soft is None and hidden:
                total = bank.normaliser
            else:
                total = log_product(event, bank.table)
            leaf = (total - finite(bank.normaliser)).masked_fill(unit.unsqueeze(-1), 0.0)
            leaves.append(self._with_point_leaves(leaf, bank, evidence, f))
        programs = program_rows.slot_programs(self, evidence)
        empty = self.empty_leaves(evidence, conditioned.banks)
        positive, arms = self.positive_emissions(leaves, conditioned.banks, programs, transfer, normalisers,
                                                retain_program_parts)
        return Inputs(leaves, events, empty, programs, positive, arms)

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
    def positive_emissions(self, leaves, banks, programs, transfer: Transfer, normalisers: torch.Tensor,
                           retain_program_parts: bool = True):
        """The positive emission of every root (`batched_plain`, `program_emissions`).

        A role arm (subject: edges 1, 2; object: edges 3, 4) is
        `B_e1(L_start + B_e2(L_end))` with `B_e(y)(z) = log Σ_z' K_e(z, z') e^{y(z')}`.
        """
        documents, slots, states = self.documents, self.slots, self.states
        cells = documents * slots
        gates = self.edge_gates().reshape(cells, 5, self.groups, self.groups)
        norms = normalisers.reshape(cells, 5, states)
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

    def normalisers(self, transfer: Transfer) -> torch.Tensor:
        """log n_e of every slot and edge `[D, Q, 5, S]`."""
        documents, slots = self.documents, self.slots
        gates = self.edge_gates().reshape(documents * slots, 5, self.groups, self.groups)
        return transfer.normalisers(gates).reshape(documents, slots, 5, self.states)

    def forward(self, inputs: Inputs, transfer: Transfer, normalisers: torch.Tensor,
                initial_flow: torch.Tensor | None = None,
                boundary: tuple[torch.Tensor, torch.Tensor] | None = None) -> Forward:
        """The partition function of every document (`forward_inner`, `chain_kernels.rs:1032`).

        Slot 0 starts from the gated initial law; slot q > 0 enters through edge 0 of its own gates.
        A padded slot is an identity, never a transition. With `boundary = (start, end)` `[D, S]`
        each document is a stretch of a longer chain: its first root receives `start` and its last
        slot meets `end` (`Boundary`, `chain_kernels.rs:367`).
        """
        documents, slots, states = self.documents, self.slots, self.states
        if boundary is None:
            x = initial_law(self.log_initial, self.initial_gates)
        else:
            x = boundary[0]
        if initial_flow is not None:
            x = x + initial_flow
        end = 0.0 if boundary is None else boundary[1]
        if slots == 0:
            return Forward(torch.zeros(documents, dtype=self.dtype, device=self.device), [], [], inputs.empty)
        emission = log_add(inputs.positive, inputs.empty)
        padded = self.padded()
        gates = self.edge_gates()[:, :, 0].unbind(1)
        norms = normalisers[:, :, 0].unbind(1)
        emissions = emission.unbind(1)
        pads = padded.unbind(1)
        entry, out = [], []
        for q in range(slots):
            before = x
            if q > 0:
                x = transfer.forward_message(0, x, gates[q], norms[q])
            entry.append(x)
            x = torch.where(pads[q].unsqueeze(-1), before, x + emissions[q])
            out.append(x)
        return Forward(log_sum(x + end, -1), entry, out, emission)

    def log_evidence_under(self, evidence: list[ChainEvidence], condition: list[ChainEvidence],
                           fixed_without_gradient: bool = False, flows=None) -> torch.Tensor:
        """log Z of `evidence` with the soft evidence of `condition` (`log_evidence_under`) `[D]`."""
        conditioned = self.conditioned(condition, fixed_without_gradient)
        return self.log_evidence_conditioned(evidence, conditioned, flows)

    def log_evidence_conditioned(self, evidence, conditioned: Conditioned, flows=None) -> torch.Tensor:
        initial_flow, transition_flow = flows if flows is not None else (None, None)
        transfer = self.transfer(transition_flow)
        normalisers = self.normalisers(transfer)
        inputs = self.inputs(evidence, conditioned, transfer, normalisers, retain_program_parts=False)
        return self.forward(inputs, transfer, normalisers, initial_flow).log_evidence

    def log_evidence(self, evidence: list[ChainEvidence]) -> torch.Tensor:
        """ℓ(e) = log P(e) per document, attached to every input (`chain_likelihood.rs:863`)."""
        return self.log_evidence_under(evidence, evidence)

    def event_nll(self, target: list[ChainEvidence], condition: list[ChainEvidence]) -> torch.Tensor:
        """−log P(target | condition) = ℓ(condition) − ℓ(target ∧ condition) per document (`event_nll`)."""
        conditioned = self.conditioned(condition, fixed_without_gradient=True)
        joint = [conjunction(t, c) for t, c in zip(target, condition)]
        return self.log_evidence_conditioned(condition, conditioned) - self.log_evidence_conditioned(joint, conditioned)

    def training_event_nll(self, target, condition, forward=None):
        """Training's two conditional objectives under one law (`training_event_nll`).

        `forward = (forward_target, rows)` adds the forward-hidden score on the listed documents;
        it is zero elsewhere.
        """
        conditioned = self.conditioned(condition, fixed_without_gradient=True)
        denominator = self.log_evidence_conditioned(condition, conditioned)
        joint = [conjunction(t, c) for t, c in zip(target, condition)]
        primary = denominator - self.log_evidence_conditioned(joint, conditioned)
        if forward is None:
            return primary, None
        forward_target, rows = forward
        extra = torch.zeros_like(denominator)
        if rows:
            joint = [conjunction(t, c) for t, c in zip(forward_target, condition)]
            score = denominator - self.log_evidence_conditioned(joint, conditioned)
            listed = torch.tensor(rows, device=self.device)
            extra = extra.index_copy(0, listed, score[listed])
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
            program_workspace_bytes=self.program_workspace_bytes,
        )

    def picked_slots(self, document: int, lists: list[list[int]]) -> "ChainCall":
        """Each listed slot set of `document` as its own chain document, sharing the document's
        tables and source (`ChainCall::picked_slots`, `chain_circuit.rs:1640`)."""
        rows, width, slots = len(lists), max(len(slots) for slots in lists), self.slots
        flat = torch.tensor([document * slots + slot_list[min(k, len(slot_list) - 1)]
                             for slot_list in lists for k in range(width)], device=self.device)

        def pick(tensor):
            documents, slot_count, *rest = tensor.shape
            return tensor.reshape(documents * slot_count, *rest)[flat].reshape(rows, width, *rest)

        def shared(tensor):
            one = tensor[document:document + 1] if tensor.shape[0] > 1 else tensor
            return one.expand(rows, *one.shape[1:])

        return ChainCall(
            counts=[len(slot_list) for slot_list in lists], potentials=[pick(p) for p in self.potentials],
            tables=[t[document:document + 1] if t.shape[0] > 1 else t for t in self.tables],
            gates=pick(self.gates), initial_gates=shared(self.initial_gates), log_initial=self.log_initial,
            log_transition=self.log_transition, groups=self.groups, no_relation=self.no_relation,
            byte_query=torch.stack([pick(query) for query in self.byte_query]),
            byte_source=shared(self.byte_source), byte_outside=shared(self.byte_outside),
            program_workspace_bytes=self.program_workspace_bytes,
            soft=None if self.soft is None else [pick(s) for s in self.soft],
            canonical=None if self.canonical is None else torch.stack([pick(c) for c in self.canonical]),
            canonical_alias=None if self.canonical_alias is None else shared(self.canonical_alias),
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
    score = bank.score()[d, q, t]
    law = bank.byte_law.rows(d, q, t).gather(1, b.unsqueeze(1)).squeeze(1)
    table = bank.table[d if bank.table.shape[0] > 1 else torch.zeros_like(d), t]
    return (score + law).unsqueeze(1) + table - finite(bank.normaliser[d, q])


def point_set_leaves(bank: Bank, entries) -> torch.Tensor:
    """Leaves `[E, S]` of exact point sets: each set's points summed in log space
    (`sparse_endpoint_leaves`, `chain_partial.rs:60`). An empty set has no mass."""
    device = bank.potential.device
    indices = [(entry, document, slot, point.token, point.byte)
               for entry, (document, slot, points) in enumerate(entries) for point in points]
    states = bank.normaliser.shape[-1]
    if not indices:
        return torch.full((len(entries), states), NEG_INF, dtype=bank.normaliser.dtype, device=device)
    owners, d, q, t, b = torch.tensor(indices, dtype=torch.long, device=device).unbind(1)
    return scatter_log_sum(_point_rows(bank, d, q, t, b), owners, len(entries))
