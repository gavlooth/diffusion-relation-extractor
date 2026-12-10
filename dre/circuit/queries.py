"""Queries of the same joint the likelihood uses: posterior laws, marginals, canonical laws, slot
queries and exact draws (`rust/crates/dre-relations/src/chain_queries.rs`, `chain_likelihood.rs`).

Posteriors are formed by an explicit backward sweep in log space, so a legal value keeps its log
mass however far below the floating range it lies (`swept_log_posteriors`,
`chain_likelihood.rs:595`). Queries carry no gradient: the Rust queries run on a detached call.
"""

from dataclasses import dataclass

import torch

from dre.circuit.call import ChainCall, Conditioned, Forward, Inputs
from dre.circuit.evidence import FIELDS, RELATION, ChainEvidence, Hidden, Point, Points, Values
from dre.circuit.log_space import NEG_INF, finite, log_add, log_product, log_sum, scatter_log_sum
from dre.circuit.transfer import Transfer

ROLE_FIELDS = ((1, 2), (3, 4))


@dataclass
class ConditionPass:
    """One evidence list's sweeps under a condition (`ConditionPass`, `chain_queries.rs:19`)."""

    call: ChainCall
    evidence: list[ChainEvidence]
    condition: list[ChainEvidence]
    conditioned: Conditioned
    transfer: Transfer
    normalisers: torch.Tensor  # [D, Q, 5, S]
    inputs: Inputs
    forward: Forward
    #: `[D, Q, S]`: message entering each root after edge 0 (α) and mass after its emission (β).
    entry: torch.Tensor
    after: torch.Tensor


@dataclass
class Posterior:
    """Log posterior laws in chain layout (`EvidencePosterior`)."""

    log_evidence: torch.Tensor  # [D]
    log_relation: torch.Tensor  # [D, Q, R], EMPTY at no_relation
    log_aliases: list[torch.Tensor]  # 4 × [D, Q, V, C]
    no_relation: int

    def log_tokens(self) -> list[torch.Tensor]:
        return [log_sum(aliases, -1) for aliases in self.log_aliases]

    def log_empty(self) -> torch.Tensor:
        return self.log_relation[:, :, self.no_relation]


@dataclass
class FieldMarginals:
    """Probabilities: relation `[D, Q, R]`, endpoints `4 × [D, Q, V + 1]` (tokens, positive NONE,
    inactive), EMPTY `[D, Q]`, log evidence `[D]` (`FieldMarginals`)."""

    relation: torch.Tensor
    endpoints: list[torch.Tensor]
    empty: torch.Tensor
    log_evidence: torch.Tensor


@torch.no_grad()
def condition_pass(call: ChainCall, condition: list[ChainEvidence], evidence: list[ChainEvidence] | None = None,
                   boundary: tuple[torch.Tensor, torch.Tensor] | None = None) -> ConditionPass:
    """Forward and backward sweep of `evidence` (default: the condition itself) under `condition`."""
    call = call.detached()
    evidence = condition if evidence is None else evidence
    conditioned = call.conditioned(condition)
    transfer = call.transfer()
    normalisers = call.normalisers(transfer)
    inputs = call.inputs(evidence, conditioned, transfer, normalisers)
    forward = call.forward(inputs, transfer, normalisers, boundary=boundary)
    documents, slots, states = call.documents, call.slots, call.states
    end = torch.zeros(documents, states, dtype=call.dtype, device=call.device) if boundary is None else boundary[1]
    padded = call.padded()
    gates = call.edge_gates()[:, :, 0]
    after = [None] * slots
    beta = end
    for q in reversed(range(slots)):
        # A padded slot is an identity: a document's last real slot meets `end` directly.
        beta = torch.where(padded[:, q].unsqueeze(-1), end, beta)
        after[q] = beta
        if q > 0:
            moved = transfer.backward_message(0, forward.emission[:, q] + beta, gates[:, q], normalisers[:, q, 0])
            beta = torch.where(padded[:, q].unsqueeze(-1), beta, moved)
    empty = torch.zeros(documents, 0, states, dtype=call.dtype, device=call.device)
    entry = torch.stack(forward.entry, 1) if slots else empty
    after_tensor = torch.stack(after, 1) if slots else empty
    return ConditionPass(call, evidence, condition, conditioned, transfer, normalisers, inputs, forward, entry,
                         after_tensor)


def root_weight(pass_: ConditionPass) -> torch.Tensor:
    """log α + log β − log Z at every root `[D, Q, S]` (`Sweep::weight`)."""
    log_z = pass_.forward.log_evidence.reshape(-1, 1, 1)
    weight = pass_.entry + pass_.after - finite(log_z)
    return weight.masked_fill(torch.isinf(log_z), NEG_INF)


def _table_rows(bank, d, t) -> torch.Tensor:
    """log π rows `[E, S]` of value `t` in document `d`."""
    return bank.table[d if bank.table.shape[0] > 1 else torch.zeros_like(d), t]


def _point_masses(bank, d, q, t, b, outside) -> torch.Tensor:
    """Posterior log mass of single points with outside messages `[P, S]`:
    ψ(t) + soft(t) + log p(b|t) + log Σ_z e^{o(z)} π(t, z) / n(z)."""
    law = bank.byte_law.rows(d, q, t).gather(1, b.unsqueeze(1)).squeeze(1)
    return bank.score()[d, q, t] + law + log_sum(outside + _table_rows(bank, d, t) - finite(bank.normaliser[d, q]), -1)


def _token_rows(bank, d, q, events, outside, documents) -> torch.Tensor:
    """Posterior log mass of every value `[E, V]` of event rows `[E, V]` with outside messages `[E, S]`:
    one product with each entry's own document table (`log_product_masses`)."""
    weights = outside - finite(bank.normaliser[d, q])
    if bank.table.shape[0] == 1:
        return events + log_product(weights.unsqueeze(0), bank.table.transpose(1, 2))[0]
    groups = {}
    for row, document in enumerate(documents):
        groups.setdefault(document, []).append(row)
    order = torch.tensor([row for document in sorted(groups) for row in groups[document]], device=d.device)
    start = 0
    out = torch.empty_like(events)
    for document in sorted(groups):
        end = start + len(groups[document])
        at = order[start:end]
        start = end
        table = bank.table[document if bank.table.shape[0] > 1 else 0].T.unsqueeze(0)  # [1, S, V]
        out[at] = log_product(weights[at].unsqueeze(0), table)[0]
    return events + out


class _Laws:
    """Accumulates value log masses: relation `[D, Q, R]`, endpoint aliases `[D, Q, V, C]`."""

    def __init__(self, laws: list[torch.Tensor]):
        self.laws = laws

    def add_tokens(self, field, bank, d, q, tokens, merge=False):
        """Token masses `[E, V]`; an endpoint token's mass spreads over its bytes by the byte law."""
        if field == RELATION:
            values = tokens
        else:
            values = tokens.unsqueeze(-1) + bank.byte_law.cell_rows(d, q)
        self.add_aliases(field, d, q, values, merge)

    def add_aliases(self, field, d, q, values, merge=False):
        if not merge:
            self.laws[field] = self.laws[field].index_put((d, q), log_add(self.laws[field][d, q], values))
            return
        law = self.laws[field]
        cells, owner = (d * law.shape[1] + q).unique(return_inverse=True)
        summed = scatter_log_sum(values.flatten(1), owner, len(cells))
        flat = law.flatten(0, 1)
        self.laws[field] = flat.index_copy(0, cells, log_add(flat[cells], summed.reshape(-1, *law.shape[2:]))).reshape(law.shape)

    def add_points(self, field, d, q, t, b, masses):
        law = self.laws[field]
        _, slots, tokens, bytes_ = law.shape
        flat = ((d * slots + q) * tokens + t) * bytes_ + b
        cells, owner = flat.unique(return_inverse=True)
        summed = scatter_log_sum(masses.unsqueeze(1), owner, len(cells)).squeeze(1)
        values = law.reshape(-1)
        self.laws[field] = values.index_put((cells,), log_add(values[cells], summed)).reshape(law.shape)


@torch.no_grad()
def posterior(pass_: ConditionPass) -> Posterior:
    """The relation and alias log laws of the pass's evidence (`swept_log_posteriors`,
    `chain_likelihood.rs:595`). Endpoint masses cover positive facts; the inactive endpoints of
    EMPTY belong to the relation's EMPTY mass."""
    call, inputs, evidence = pass_.call, pass_.inputs, pass_.evidence
    documents, slots, states = call.documents, call.slots, call.states
    banks = pass_.conditioned.banks
    device = call.device
    cells = documents * slots
    weight = root_weight(pass_)
    padded = call.padded()
    laws = _Laws([torch.full((documents, slots, call.classes(RELATION)), NEG_INF, dtype=call.dtype, device=device)]
                 + [torch.full((documents, slots, call.classes(f), call.byte_source.shape[2]), NEG_INF,
                               dtype=call.dtype, device=device) for f in range(1, FIELDS)])
    if slots == 0:
        return Posterior(pass_.forward.log_evidence, laws.laws[0], laws.laws[1:], call.no_relation)
    laws.laws[RELATION][:, :, call.no_relation] = log_sum(weight + inputs.empty, -1).masked_fill(padded, NEG_INF)

    program_cells = {(d, program.slot) for program in inputs.programs if program is not None for d in program.documents}
    gates = call.edge_gates().reshape(cells, 5, call.groups, call.groups)
    norms = pass_.normalisers.reshape(cells, 5, states)
    leaves = [leaf.reshape(cells, states) for leaf in inputs.leaves]
    roles = [role.reshape(cells, states) for role in inputs.arms["roles"]]
    plain = [(d, q) for d in range(documents) for q in range(call.counts[d]) if (d, q) not in program_cells]
    if plain:
        d, q = torch.tensor(plain, dtype=torch.long, device=device).unbind(1)
        at = d * slots + q
        w = weight.reshape(cells, states)[at]
        outside = [None] * FIELDS
        outside[RELATION] = w + roles[0][at] + roles[1][at]
        for role, (first, second) in enumerate(ROLE_FIELDS):
            context = w + leaves[RELATION][at] + roles[1 - role][at]
            entering = pass_.transfer.forward_message(first, context, gates[at, first], norms[at, first])
            moved = pass_.transfer.backward_message(second, leaves[second][at], gates[at, second], norms[at, second])
            outside[first] = entering + moved
            outside[second] = pass_.transfer.forward_message(second, entering + leaves[first][at],
                                                             gates[at, second], norms[at, second])
        for f in range(FIELDS):
            bank = banks[f]
            event = inputs.events[f]
            point_rows = [i for i, (dd, qq) in enumerate(plain) if isinstance(evidence[dd].fields[qq][f], Points)]
            token_rows = sorted(set(range(len(plain))) - set(point_rows))
            if token_rows:
                k = torch.tensor(token_rows, device=device)
                token_documents = [plain[i][0] for i in token_rows]
                laws.add_tokens(f, bank, d[k], q[k], _token_rows(
                    bank, d[k], q[k], event[d[k], q[k]], outside[f][k], token_documents))
            points = [(i, point.token, point.byte) for i in point_rows
                      for point in evidence[plain[i][0]].fields[plain[i][1]][f].points]
            if points:
                owner, t, b = torch.tensor(points, dtype=torch.long, device=device).unbind(1)
                pd, pq = d[owner], q[owner]
                masses = _point_masses(bank, pd, pq, t, b, outside[f][owner])
                laws.add_points(f, pd, pq, t, b, masses)
    for program in inputs.programs:
        if program is not None:
            _program_posterior(pass_, program, weight, gates, norms, laws)
    return Posterior(pass_.forward.log_evidence, laws.laws[RELATION], laws.laws[1:], call.no_relation)


def _program_posterior(pass_, program, weight, gates, norms, laws: _Laws) -> None:
    """Value masses of every entry of one slot program (the program terms of `Derivatives`)."""
    call, slot = pass_.call, program.slot
    banks = pass_.conditioned.banks
    parts = pass_.inputs.arms["programs"].of(slot)
    rows = program.row_documents
    context = weight[torch.tensor(rows, device=call.device), slot]  # [rows, S]
    relation, roles = parts["relation"], parts["roles"]
    outsides = {}
    if program.entries[0]:
        owners = [row for row, _, _ in program.entries[0]]
        outsides[RELATION] = [(program.entries[0], 1, context[owners] + roles[0][owners] + roles[1][owners])]
    for segment, (first, second) in zip((1, 2), ROLE_FIELDS):
        entries = program.entries[segment]
        if not entries:
            continue
        owners = [row for row, _, _ in entries]
        cells = torch.tensor([rows[row] * call.slots + slot for row in owners], device=call.device)
        root = context[owners] + relation[owners] + roles[2 - segment][owners]
        entering = pass_.transfer.forward_message(first, root, gates[cells, first], norms[cells, first])
        moved = pass_.transfer.backward_message(second, parts["ends"][segment - 1], gates[cells, second],
                                                norms[cells, second])
        end_outside = pass_.transfer.forward_message(second, entering + parts["starts"][segment - 1],
                                                     gates[cells, second], norms[cells, second])
        outsides[first] = [(entries, 1, entering + moved)]
        outsides[second] = [(entries, 2, end_outside)]
    for f, groups in outsides.items():
        bank = banks[f]
        event = pass_.inputs.events[f]
        for entries, side, outside in groups:
            _add_entries(call, laws, bank, f, [rows[entry[0]] for entry in entries],
                         slot, entries, side, event, outside)


def _add_entries(call, laws: _Laws, bank, field, documents, slot, entries, side, event, outside) -> None:
    """Evaluate every entry of a field together, including repeated document/slot cells."""
    device = call.device
    points, tokens, aliases = [], [], []
    for i, entry in enumerate(entries):
        spec = entry[side]
        if spec[0] in ("point", "set"):
            points.extend((i, point.token, point.byte)
                          for point in ((spec[1],) if spec[0] == "point" else spec[1]))
        elif spec[0] == "except_points":
            aliases.append(i)
        else:
            tokens.append(i)
    d = torch.tensor(documents, dtype=torch.long, device=device)
    q = torch.full_like(d, slot)
    if points:
        owner, t, b = torch.tensor(points, dtype=torch.long, device=device).unbind(1)
        pd, pq = d[owner], q[owner]
        masses = _point_masses(bank, pd, pq, t, b, outside[owner])
        laws.add_points(field, pd, pq, t, b, masses)
    if tokens:
        at = torch.tensor(tokens, dtype=torch.long, device=device)
        dt, qt = d[at], q[at]
        values = bank.score()[dt, qt].clone()
        plain, single, included, excluded = [], [], [], []
        for row, i in enumerate(tokens):
            spec = entries[i][side]
            if spec[0] == "plain":
                plain.append(row)
            elif spec[0] == "value":
                single.append(row)
                included.append((row, spec[1]))
            elif spec[0] == "except":
                excluded.extend((row, value) for value in spec[1])
            else:
                raise ValueError(f"unknown leaf {spec[0]}")
        allowed = torch.ones_like(values, dtype=torch.bool)
        if single:
            allowed[torch.tensor(single, device=device)] = False
            row, value = torch.tensor(included, device=device).unbind(1)
            allowed[row, value] = True
        if excluded:
            row, value = torch.tensor(excluded, device=device).unbind(1)
            allowed[row, value] = False
        values = values.masked_fill(~allowed, NEG_INF)
        if plain:
            row = torch.tensor(plain, device=device)
            values[row] = event[dt[row], qt[row]]
        values = _token_rows(bank, dt, qt, values, outside[at], [documents[i] for i in tokens])
        laws.add_tokens(field, bank, dt, qt, values, merge=True)
    if aliases:
        at = torch.tensor(aliases, dtype=torch.long, device=device)
        dt, qt = d[at], q[at]
        law = bank.byte_law.cell_rows(dt, qt).clone()
        excluded = [(row, point.token, point.byte) for row, i in enumerate(aliases) for point in entries[i][side][1]]
        if excluded:
            row, token, byte = torch.tensor(excluded, device=device).unbind(1)
            law[row, token, byte] = NEG_INF
        total = log_sum(law, -1)
        tokens = _token_rows(bank, dt, qt, bank.score()[dt, qt] + total, outside[at], [documents[i] for i in aliases])
        share = law - finite(total).unsqueeze(-1)
        laws.add_aliases(field, dt, qt, tokens.unsqueeze(-1) + share, merge=True)


# ---- marginals --------------------------------------------------------------------------------


@torch.no_grad()
def marginals(call: ChainCall, condition: list[ChainEvidence]) -> FieldMarginals:
    """Probabilities of every field under `condition` (`ChainCall::marginals`, `field_marginals`)."""
    return field_marginals(posterior(condition_pass(call, condition)))


def field_marginals(law: Posterior) -> FieldMarginals:
    empty = law.log_empty().exp()
    return FieldMarginals(relation=law.log_relation.exp(),
                          endpoints=[torch.cat([tokens.exp(), empty.unsqueeze(-1)], -1) for tokens in law.log_tokens()],
                          empty=empty, log_evidence=law.log_evidence)


@dataclass
class CanonicalMarginals:
    """Canonical endpoint laws: per raw boundary, positive NONE, then inactive, as log masses
    (`CanonicalFieldMarginals`, `project_canonical`)."""

    log_relation: torch.Tensor
    log_endpoints: list[torch.Tensor]  # 4 × [D, Q, M + 1]
    log_aliases: list[torch.Tensor]


def canonical_marginals(law: Posterior, alias: torch.Tensor, boundaries: int, no_relation: int) -> CanonicalMarginals:
    """Each canonical boundary's aliases summed in log space (`FieldReference::canonical_log_mass`).

    `alias` `[D, V, C]` is the boundary index of each (token, byte), −1 where it has none;
    `boundaries` counts the boundaries including positive NONE. Index `boundaries` is inactive: the
    relation's EMPTY mass.
    """
    if not bool(torch.isfinite(law.log_evidence).all()):
        raise ValueError("no normalized posterior for impossible evidence")
    documents, slots = law.log_relation.shape[:2]
    inactive = law.log_relation[:, :, no_relation]
    endpoints = []
    for aliases in law.log_aliases:
        flat = aliases.reshape(documents, slots, -1)
        index = alias.reshape(documents, 1, -1).expand(documents, slots, -1)
        legal = index >= 0
        index = torch.where(legal, index, torch.full_like(index, boundaries))
        values = flat.masked_fill(~legal, NEG_INF)
        top = torch.full((documents, slots, boundaries + 1), NEG_INF, dtype=flat.dtype, device=flat.device)
        top = finite(top.scatter_reduce(2, index, values, "amax"))
        mass = torch.zeros_like(top).scatter_add(2, index, torch.exp(values - top.gather(2, index)))
        canonical = torch.where(mass > 0, torch.log(mass.clamp_min(torch.finfo(mass.dtype).tiny)), NEG_INF) + top
        canonical[:, :, boundaries] = inactive
        endpoints.append(canonical)
    return CanonicalMarginals(law.log_relation, endpoints, law.log_aliases)


# ---- slot queries -----------------------------------------------------------------------------


@dataclass
class SlotQuery:
    """One slot of a document under its own evidence and condition (`SlotQuery`)."""

    slot: int
    evidence: list
    condition: list


@dataclass
class SlotRoleQuery:
    """A positive event at a slot with unions of exact (start, end) pairs per role (`SlotRoleQuery`)."""

    slot: int
    relation: int
    pairs: tuple[list, list]


@dataclass
class SlotAnswers:
    """The condition's log Z per document, each log evidence query's log Z, each law query's relation
    law with local EMPTY at the no-relation class (`SlotAnswers`)."""

    log_condition: list[float]
    log_evidence: list[float]
    relation: list[list[float]]


def picked_evidence(own: ChainEvidence, fields, slots) -> ChainEvidence:
    """The document's tuple exclusions and supplied mentions with the listed slots' own fields."""
    return ChainEvidence(
        fields=[list(f) for f in fields], absent=list(own.absent),
        slot_absent=[own.absent_at(slot)[len(own.absent):] for slot in slots] if own.slot_absent else [],
        supplied_endpoint_mentions=own.supplied_endpoint_mentions,
        slot_endpoint_pairs=[list(own.slot_endpoint_pairs[slot]) for slot in slots] if own.slot_endpoint_pairs else [],
    )


@torch.no_grad()
def slot_queries(pass_: ConditionPass, document: int, log_evidence: list[SlotQuery], laws: list[SlotQuery],
                 target_pairs=None) -> SlotAnswers:
    """Queries of the pass's condition with one slot under its own evidence and condition instead
    (`slot_queries_on_pass`, `chain_queries.rs:516`): every other slot keeps the condition, so each
    query is its slot alone between the messages entering and leaving it in the pass."""
    log_condition = pass_.forward.log_evidence.tolist()
    call, own = pass_.call, pass_.condition[document]
    answers = []
    if log_evidence:
        slots = [query.slot for query in log_evidence]
        picked = call.picked_slots(document, [[slot] for slot in slots])
        condition = [picked_evidence(own, [query.condition], [query.slot]) for query in log_evidence]
        evidence = [picked_evidence(own, [query.evidence], [query.slot]) for query in log_evidence]
        if target_pairs is not None:
            for i, pairs in enumerate(target_pairs):
                for role, role_pairs in enumerate(pairs):
                    if role_pairs is not None:
                        evidence[i].set_slot_endpoint_pairs(0, role, role_pairs)
        conditioned = picked.conditioned(condition)
        transfer = pass_.transfer
        at = torch.tensor(slots, device=call.device)
        normalisers = pass_.normalisers[document, at].unsqueeze(1)
        inputs = picked.inputs(evidence, conditioned, transfer, normalisers)
        emission = log_add(inputs.positive, inputs.empty)[:, 0]
        answers = log_sum(pass_.entry[document, at] + emission + pass_.after[document, at], -1).tolist()
    relation = []
    if laws:
        slots = [query.slot for query in laws]
        picked = call.picked_slots(document, [[slot] for slot in slots])
        at = torch.tensor(slots, device=call.device)
        boundary = (pass_.entry[document, at], pass_.after[document, at])
        law = posterior(condition_pass(
            picked, [picked_evidence(own, [query.condition], [query.slot]) for query in laws],
            [picked_evidence(own, [query.evidence], [query.slot]) for query in laws], boundary))
        relation = law.log_relation[:, 0].exp().tolist()
    return SlotAnswers(log_condition, answers, relation)


@torch.no_grad()
def role_slot_queries(pass_: ConditionPass, document: int, targets: list[SlotRoleQuery], laws: list[SlotQuery]) -> SlotAnswers:
    """Score exact paired-endpoint unions and relation reveals on one conditioned pass
    (`role_slot_queries`, `chain_queries.rs:461`). The slot's legal support stays part of each event."""
    own = pass_.condition[document]
    queries, pairs = [], []
    for target in targets:
        if target.relation == pass_.call.no_relation:
            raise ValueError("a role query is a positive event")
        condition = list(own.fields[target.slot])
        evidence = list(condition)
        relation = condition[RELATION]
        allowed = isinstance(relation, Hidden) or (isinstance(relation, Values) and target.relation in relation.values)
        evidence[RELATION] = Values((target.relation,) if allowed else ())
        at_slot = []
        for role in range(2):
            first = 2 * role + 1

            def admits(field_index, point):
                value = condition[field_index]
                if isinstance(value, Values):
                    return point.token in value.values
                if isinstance(value, Points):
                    return point in value.points
                return True

            role_pairs = own.endpoint_pairs(target.slot, role)
            supplied = own.supplied_endpoint_mentions
            valid = sorted({pair for pair in target.pairs[role]
                            if admits(first, pair[0]) and admits(first + 1, pair[1])
                            and (role_pairs is None or pair in role_pairs) and (supplied is None or pair in supplied)})
            starts = sorted({pair[0] for pair in valid})
            ends = sorted({pair[1] for pair in valid})
            if valid and len(starts) * len(ends) == len(valid):
                evidence[first], evidence[first + 1] = Points(tuple(starts)), Points(tuple(ends))
                at_slot.append(None)
            else:
                at_slot.append(valid)
        queries.append(SlotQuery(target.slot, evidence, condition))
        pairs.append(at_slot)
    return slot_queries(pass_, document, queries, laws, pairs)


def proposal_event(pass_: ConditionPass, document: int, slot: int, field: int, sample) -> object:
    """The canonical event of a proposed value (`proposal_event`): a relation class, EMPTY's
    inactive endpoint, or every alias of the drawn point's raw boundary."""
    call = pass_.call
    value = sample.facts[slot][field]
    if field == RELATION:
        return Values((value,))
    if value == call.classes(field):
        return Values((call.classes(field),))
    point = sample.endpoints[slot][field - 1]
    if call.canonical_alias is None:
        return Points((point,))
    alias = call.canonical_alias[document if call.canonical_alias.shape[0] > 1 else 0]
    boundary = int(alias[point.token, point.byte])
    if boundary < 0:
        return Points((point,))
    hits = (alias == boundary).nonzero().tolist()
    return Points(tuple(Point(t, b) for t, b in hits))


@torch.no_grad()
def proposal_log_probabilities(pass_: ConditionPass, law: Posterior, samples, requested) -> list[list[list]]:
    """Log probability of each requested proposed canonical event, including local EMPTY
    (`proposal_log_probabilities_for_fields`); `requested[d]` lists (slot, field) pairs."""
    scores = [[[None] * FIELDS for _ in range(count)] for count in pass_.call.counts]
    for d, fields in enumerate(requested):
        for slot, field in fields:
            event = proposal_event(pass_, d, slot, field, samples[d])
            if isinstance(event, Values):
                value = event.values[0] if field == RELATION else pass_.call.no_relation
                scores[d][slot][field] = float(law.log_relation[d, slot, value])
            else:
                masses = torch.stack([law.log_aliases[field - 1][d, slot, p.token, p.byte] for p in event.points])
                scores[d][slot][field] = float(log_sum(masses, 0))
    return scores
